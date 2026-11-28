"""GraphRAG 统一入口 —— CLI 参数解析，支持 ingest 和 query 模式"""

import argparse
import glob
import json
import logging
import os
from pathlib import Path
import sys

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config.settings import Settings
from src.errors import ConfigError, GraphRAGError, InputError
from src.llm.deepseek import DeepSeekAdapter
from src.pipeline.conversation import ConversationManager
from src.pipeline.ingestion import IngestionPipeline
from src.pipeline.query import QueryPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("graphrag")


def create_llm(settings: Settings):
    """根据配置创建 LLM 实例，严格单一配置源。"""
    provider = settings.llm.get("provider", "deepseek")
    if provider == "deepseek":
        api_key = settings.llm.get("api_key") or os.getenv("LLM_API_KEY", "")
        if not api_key:
            raise ConfigError("LLM API key not set. Set LLM_API_KEY env var or llm.api_key in config.yaml")
        base_url = settings.llm.get("base_url")
        default_model = settings.llm.get("default_model")
        if not base_url or not default_model:
            raise ConfigError("llm.base_url 和 llm.default_model 必须配置")
        return DeepSeekAdapter(
            api_key=api_key,
            base_url=base_url,
            default_model=default_model,
            timeout=settings.llm.get("timeout", 120),
            max_retries=settings.llm.get("max_retries", 2),
            log_prompts=settings.llm.get("log_prompts", False),
            connect_timeout=settings.llm.get("connect_timeout"),
            temperature=settings.llm.get("temperature", 0.3),
            max_tokens=settings.llm.get("max_tokens", 32768),
            max_inflight=settings.llm.get("max_inflight"),
            backup_base_url=settings.llm.get("backup_base_url"),
            backup_model=settings.llm.get("backup_model"),
        )
    raise ConfigError(f"Unsupported LLM provider: {provider}")


def _read_non_empty_text(file_path: Path) -> str:
    if not file_path.is_file():
        raise InputError(f"输入文件不存在: {file_path}")
    try:
        text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"无法以 UTF-8 读取输入文件 {file_path}: {exc}") from exc
    if not text.strip():
        raise InputError(f"输入文件内容为空: {file_path}")
    return text


def cmd_ingest(args):
    """入库命令（支持单文件、--text_dir 批量 Manifest 与 --replace 原子替换）"""
    import hashlib

    settings = Settings.load(args.config)
    logger.info("Effective config: %s", json.dumps(settings.effective_config(redact=True), ensure_ascii=False))
    llm = create_llm(settings)
    pipeline = IngestionPipeline(settings, llm)

    if args.file:
        file_path = Path(args.file)
        texts = [_read_non_empty_text(file_path)]
        logger.info("Loaded file: %s (%d chars)", args.file, len(texts[0]))
        source = args.source or file_path.name
    elif args.text is not None:
        if not args.text.strip():
            raise InputError("--text 内容不能为空")
        texts = [args.text]
        source = args.source
    elif args.text_dir:
        dir_path = Path(args.text_dir)
        if not dir_path.is_dir():
            raise InputError(f"输入目录不存在: {args.text_dir}")
        text_files = []
        for pat in ("*.txt", "*.md"):
            text_files.extend(glob.glob(os.path.join(args.text_dir, pat)))
        if not text_files:
            raise InputError(f"目录 {args.text_dir} 中未找到 .txt 或 .md 文件")
        batch_manifest_path = Path(settings.paths.get("extracted_dir", "extracted")) / "batch_manifest.json"
        batch_entries: list[dict] = []
        for tf in sorted(text_files):
            tf_path = Path(tf)
            text = _read_non_empty_text(tf_path)
            src_name = args.source or tf_path.name
            res_list = pipeline.run_from_texts([text], source_doc=src_name, skip_resolution=args.skip_resolution)
            res = res_list[0] if res_list else {}
            batch_entries.append(
                {
                    "file": str(tf_path),
                    "source_doc": src_name,
                    "document_id": res.get("document_id", ""),
                    "status": res.get("status", "completed"),
                    "outputs_checksum": res.get("outputs_checksum", ""),
                }
            )
        batch_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = batch_manifest_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {"text_dir": str(dir_path), "total_files": len(batch_entries), "items": batch_entries},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, batch_manifest_path)
        logger.info("Processed %d text files from %s (batch_manifest=%s)", len(text_files), args.text_dir, batch_manifest_path)
        return 0
    else:
        raise InputError("Provide --file, --text, or --text_dir")

    if getattr(args, "replace", False):
        from src.storage.lifecycle import DocumentLifecycleManager
        from src.storage.neo4j_client import Neo4jClient

        old_doc_id = hashlib.sha256((source or "文档-1").encode()).hexdigest()[:24]
        neo = settings.neo4j
        c = Neo4jClient(
            uri=neo.get("uri", "bolt://localhost:7687"),
            user=neo.get("user", "neo4j"),
            password=neo.get("password", ""),
            database=neo.get("database", "neo4j"),
            graph_name=neo.get("graph", "default"),
        )
        try:
            DocumentLifecycleManager(c).replace_document(
                pipeline,
                old_doc_id,
                texts[0],
                source or "文档-1",
                extracted_dir=settings.paths.get("extracted_dir", "extracted"),
                skip_resolution=args.skip_resolution,
            )
        finally:
            c.close()
        return 0

    pipeline.run_from_texts(texts, source_doc=source, skip_resolution=args.skip_resolution)
    return 0


def cmd_query(args):
    """查询命令"""
    import inspect

    settings = Settings.load(args.config)
    logger.info("Effective config: %s", json.dumps(settings.effective_config(redact=True), ensure_ascii=False))
    llm = create_llm(settings)
    pipeline = QueryPipeline(settings, llm)
    conv = ConversationManager()
    enable_rewrite = bool((settings.retrieval or {}).get("enable_query_rewrite", True))
    ask_params = inspect.signature(pipeline.ask).parameters

    def _ask_with_conv(raw_query: str) -> dict:
        if enable_rewrite and conv.history:
            rw = conv.rewrite_query(raw_query, llm=llm)
            resolved_q = rw.get("rewritten_query", raw_query)
            intent = rw.get("intent", "local")
        else:
            resolved_q = conv.resolve_pronouns(raw_query)
            intent = conv.detect_intent(resolved_q)
        kwargs = {}
        if "conversation_context" in ask_params:
            kwargs["conversation_context"] = conv.recent_context
        if "intent" in ask_params:
            kwargs["intent"] = intent
        return pipeline.ask(resolved_q, **kwargs)

    try:
        if args.query is not None:
            if not args.query.strip():
                raise InputError("--query 内容不能为空")
            result = _ask_with_conv(args.query)
            print(f"\n{'='*60}\n{result['answer']}\n{'='*60}")
            if args.verbose:
                print(f"\n[上下文路径]\n{result.get('context', 'N/A')}")
        else:
            print("领域GraphRAG 交互查询模式 (输入 quit 退出, verbose 显示详细上下文)")
            while True:
                try:
                    query = input("\n> ").strip()
                    if not query:
                        continue
                    if query.lower() == "quit":
                        break
                    if query.lower() == "verbose":
                        args.verbose = not args.verbose
                        print(f"verbose = {args.verbose}")
                        continue

                    result = _ask_with_conv(query)
                    print(f"\n{result['answer']}\n")
                    if args.verbose:
                        print(f"[上下文路径]\n{result.get('context', 'N/A')}\n")
                    conv.add_turn(query, result["answer"], [p["entry_entity"] for p in result.get("paths", []) if p.get("entry_entity")])
                except KeyboardInterrupt:
                    print("\n")
                    break
    finally:
        pipeline.close()
    return 0


def cmd_rollback_synonyms(args):
    """按 run_id 精确撤回某批次同义边与上下位边。"""
    from src.resolution.synonym_engine import SynonymEdgeEngine
    from src.storage.neo4j_client import Neo4jClient

    settings = Settings.load(args.config)
    neo = settings.neo4j
    c = Neo4jClient(
        uri=neo.get("uri", "bolt://localhost:7687"),
        user=neo.get("user", "neo4j"),
        password=neo.get("password", ""),
        database=neo.get("database", "neo4j"),
        graph_name=neo.get("graph", "default"),
    )
    try:
        deleted = SynonymEdgeEngine.rollback_run(c, args.run_id)
        print(json.dumps({"run_id": args.run_id, "deleted_edges": deleted}, ensure_ascii=False))
    finally:
        c.close()
    return 0


def cmd_migrate_indexes(args):
    """创建并验证版本化向量索引，可选清理旧固定名向量索引。"""
    settings = Settings.load(args.config)
    from src.storage.neo4j_client import Neo4jClient
    from src.storage.vector_index import VectorIndexManager

    neo = settings.neo4j
    emb = settings.embedding
    c = Neo4jClient(
        uri=neo.get("uri", "bolt://localhost:7687"),
        user=neo.get("user", "neo4j"),
        password=neo.get("password", ""),
        database=neo.get("database", "neo4j"),
        graph_name=neo.get("graph", "default"),
    )
    try:
        vm = VectorIndexManager(
            c,
            model_name=emb.get("model_name", "paraphrase-multilingual-MiniLM-L12-v2"),
            device=emb.get("device", "cpu"),
            offline_mode=bool(emb.get("offline_mode", False)),
            versioned_index=bool(emb.get("versioned_index", True)),
        )
        report = vm.migrate_legacy_indexes(drop_legacy=bool(args.drop_legacy))
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        c.close()
    return 0


def main():
    parser = argparse.ArgumentParser(description="领域GraphRAG - Domain Knowledge Graph RAG System")
    parser.add_argument("--config", "-c", default="config.yaml", help="配置文件路径")

    sub = parser.add_subparsers(dest="command", help="子命令")

    ingest = sub.add_parser("ingest", help="入库：文本 → 知识图谱")
    ingest_inputs = ingest.add_mutually_exclusive_group(required=True)
    ingest_inputs.add_argument("--file", "-f", help="单个文件路径（.md/.txt）")
    ingest_inputs.add_argument("--text", help="入库文本")
    ingest_inputs.add_argument("--text_dir", help="文本目录（.txt/.md）")
    ingest.add_argument("--source", default="", help="来源文档名")
    ingest.add_argument("--skip-resolution", action="store_true", help="跳过实体消歧")
    ingest.add_argument("--replace", action="store_true", help="以原子 V1->V2 方式替换已有同名文档")

    query = sub.add_parser("query", help="查询：自然语言问答")
    query.add_argument("--query", "-q", help="单次查询（不指定则进入交互模式）")
    query.add_argument("--verbose", "-v", action="store_true", help="显示检索上下文")

    migrate = sub.add_parser("migrate-indexes", help="迁移并校验版本化向量索引，可选清理旧索引")
    migrate.add_argument("--drop-legacy", action="store_true", help="在新索引 ONLINE 后删除旧索引")

    rb_syn = sub.add_parser("rollback-synonyms", help="按 run_id 精确撤回同义边/上下位边")
    rb_syn.add_argument("--run-id", required=True, help="同义边批次 run_id")

    args = parser.parse_args()

    try:
        if args.command == "ingest":
            return cmd_ingest(args)
        if args.command == "query":
            return cmd_query(args)
        if args.command == "migrate-indexes":
            return cmd_migrate_indexes(args)
        if args.command == "rollback-synonyms":
            return cmd_rollback_synonyms(args)
        parser.print_help()
        return 2
    except GraphRAGError as exc:
        logger.error("[%s] %s", exc.error_code.value, exc)
        return exc.exit_code
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        logger.exception("Unhandled error: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
