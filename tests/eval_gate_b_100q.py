"""Gate B 100-question end-to-end RAG benchmark on local Neo4j + real Embedding + real bge-reranker-base."""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import Settings
from src.extraction.chunker import SmartChunker
from src.llm.base import BaseLLM
from src.pipeline.conversation import ConversationManager
from src.pipeline.query import QueryPipeline
from src.storage.graph_builder import GraphBuilder, make_entity_id, make_fact_id
from src.storage.neo4j_client import Neo4jClient
from src.storage.vector_index import VectorIndexManager

EMBEDDING_MODEL = str(PROJECT_ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2")
RERANKER_MODEL = str(PROJECT_ROOT / "models" / "bge-reranker-base")
DATASET_PATH = PROJECT_ROOT / "tests" / "golden_dataset_100.json"


CORPUS_SECTIONS = [
    ("sec_01", "1.1 碎屑岩储层岩性", "细砂岩与中砂岩属于典型碎屑岩储层骨架岩石，颗粒分选较好，原生粒间孔隙发育。", [("细砂岩", "岩石", "碎屑岩储层骨架岩石"), ("中砂岩", "岩石", "中等粒度碎屑岩"), ("碎屑岩储层", "储层类型", "以砂岩为主的储集层")], [("细砂岩属于碎屑岩储层骨架岩石，原生粒间孔隙发育。", ["细砂岩", "碎屑岩储层"])], [("细砂岩", "碎屑岩储层", "属于")]),
    ("sec_02", "1.2 Ⅰ类有效储层判定标准", "温度大于120℃且地层水矿化度正常时，细砂岩有效孔隙度>=12%且渗透率>=1.0mD可判定为Ⅰ类有效储层。", [("有效孔隙度", "参数", "有效连通孔隙占比"), ("Ⅰ类有效储层", "储层等级", "高产优质储层")], [("温度>120℃时细砂岩有效孔隙度>=12%且渗透率>=1.0mD判定为Ⅰ类有效储层。", ["细砂岩", "有效孔隙度", "Ⅰ类有效储层"])], [("有效孔隙度", "Ⅰ类有效储层", "判定")]),
    ("sec_03", "2.1 核磁共振测井原理", "核磁共振测井通过观测氢核弛豫T2谱分布，直接反演岩石有效孔隙度与可动流体饱和度，不受骨架岩性影响。", [("核磁共振测井", "测井方法", "氢核T2弛豫测井"), ("T2谱", "测井曲线", "横向弛豫时间谱")], [("核磁共振测井观测T2谱分布直接反演有效孔隙度，不受骨架岩性影响。", ["核磁共振测井", "T2谱", "有效孔隙度"])], [("核磁共振测井", "有效孔隙度", "测量")]),
    ("sec_04", "2.2 NMR 现场解释参数", "现场作业中 NMR 测井通常设定 T2 截止值为 33ms，用于区分束缚流体与自由流体，评估储层可动流体比例。", [("NMR", "测井方法", "核磁共振测井简称"), ("T2截止值", "参数", "束缚流体与自由流体分界")], [("NMR测井设定T2截止值33ms，用于区分束缚流体与自由流体。", ["NMR", "T2截止值"])], [("NMR", "T2截止值", "设定")]),
    ("sec_05", "2.3 自然伽马测井", "自然伽马测井反映地层泥质含量，泥岩由于富含钾铀钍放射性元素而表现为高自然伽马异常。", [("自然伽马测井", "测井方法", "地层天然放射性测量"), ("泥岩", "岩石", "富含粘土高放射性非储层")], [("自然伽马测井反映地层泥质含量，泥岩因富含钾铀钍而表现高异常。", ["自然伽马测井", "泥岩"])], [("自然伽马测井", "泥岩", "识别")]),
    ("sec_06", "2.4 GR 泥质校正公式", "当 GR 值超过 95 API 时指示纯泥岩基线，测井解释需采用 Larionov 非线性公式校正泥质含量。", [("GR", "测井曲线", "自然伽马曲线简称"), ("Larionov公式", "解释方法", "非线性泥质含量校正公式")], [("GR超过95 API指示纯泥岩基线，需用Larionov公式校正泥质含量。", ["GR", "Larionov公式"])], [("GR", "Larionov公式", "采用")]),
    ("sec_07", "3.1 储层分级定量表", "| 储层级别 | 孔隙度范围 | 渗透率(mD) | 含油饱和度 |\n| --- | --- | --- | --- |\n| Ⅰ类 | >=12% | >=1.0 | >=60% |\n| Ⅱ类 | 8%~12% | 0.2~1.0 | 45%~60% |\n| Ⅲ类 | 5%~8% | 0.05~0.2 | 30%~45% |", [("Ⅱ类储层", "储层等级", "中等物性储层"), ("Ⅲ类差储层", "储层等级", "低孔低渗差储层")], [("Ⅱ类储层孔隙度8%~12%、含油饱和度45%~60%；Ⅲ类差储层孔隙度5%~8%、渗透率下限0.05mD、含油饱和度30%~45%。", ["Ⅱ类储层", "Ⅲ类差储层"])], []),
    ("sec_08", "4.1 潜油电泵采油机组", "潜油电泵适用于高产液深井采油作业，井下机组由多级离心泵、保护器和潜油电机三大部件组成。", [("潜油电泵", "设备", "井下电动离心采油系统"), ("多级离心泵", "部件", "井下增压泵"), ("潜油电机", "部件", "井下异步驱动电机")], [("潜油电泵由多级离心泵、保护器和潜油电机组成，适用于高产液深井。", ["潜油电泵", "多级离心泵", "潜油电机"])], [("潜油电泵", "多级离心泵", "包含")]),
    ("sec_09", "4.2 ESP 供电与保护器功能", "ESP 井下潜油电机通常采用高耐温绝缘电缆供电，配套保护器承担密封隔离井液进入电机、平衡压差与传递轴向推力的核心作用。", [("ESP", "设备", "潜油电泵英文简称"), ("保护器", "部件", "ESP电机密封隔离部件")], [("ESP保护器起密封隔离井液与平衡电机内外压差作用，潜油电机由高耐温电缆供电。", ["ESP", "保护器", "潜油电机"])], [("ESP", "保护器", "包含")]),
    ("sec_10", "4.3 防喷器试压标准表", "35MPa 高压环形防喷器与 70MPa 闸板防喷器均按照 API-16A 标准执行试压；35MPa 级防喷器密封胶芯耐温上限为 150℃，70MPa 级防喷器本体静水压试压需按 70MPa 额定工作压力校验。", [("高压环形防喷器", "设备", "井口环形防喷装置"), ("API-16A", "规范标准", "防喷器检验试压标准")], [("35MPa环形防喷器和70MPa防喷器均按API-16A试压，35MPa胶芯耐温上限150℃。", ["高压环形防喷器", "API-16A"])], [("高压环形防喷器", "API-16A", "遵循")]),
    ("sec_11", "5.1 声波时差测井 DT 响应", "声波时差测井 DT 测量纵波穿透地层的单位长度传播时间；在高孔隙度砂岩与含气层中声波时差显著增大并常伴随周波跳跃。", [("声波时差测井", "测井方法", "测量地层纵波传播时差"), ("DT", "测井曲线", "声波时差缩写")], [("高孔隙度含气砂岩中DT声波时差显著增大并伴随周波跳跃。", ["声波时差测井", "DT"])], [("声波时差测井", "DT", "简称")]),
    ("sec_12", "5.2 Wyllie 时间平均方程", "利用 DT 声波时差曲线计算地层孔隙度时，经典解释采用 Wyllie 时间平均方程结合骨架与流体时差完成定量求取。", [("Wyllie时间平均方程", "解释方法", "声波时差求孔隙度经验公式")], [("Wyllie时间平均方程利用DT声波时差定量计算地层孔隙度。", ["Wyllie时间平均方程", "DT"])], [("Wyllie时间平均方程", "DT", "使用")]),
    ("sec_13", "5.3 密度测井 RHOB 响应", "密度测井 RHOB 通过伽马康普顿散射测量地层体积密度；在含气砂岩层段由于天然气密度低，RHOB 测井读数明显降低。", [("密度测井", "测井方法", "地层体积密度测量"), ("RHOB", "测井曲线", "体积密度曲线简称")], [("RHOB测量地层体积密度，天然气密度低使含气砂岩段RHOB明显降低。", ["密度测井", "RHOB"])], [("密度测井", "RHOB", "简称")]),
    ("sec_14", "5.4 中子孔隙度 NPHI 与气层交会", "中子孔隙度测井 NPHI 在泥岩段因粘土束缚水含氢量高而读数偏高；当与 RHOB 交会时，含气层因天然气含氢指数低而使 NPHI 偏小、RHOB 降低形成挖掘效应包络。", [("NPHI", "测井曲线", "中子孔隙度曲线简称"), ("挖掘效应", "测井现象", "气层中子密度交会现象")], [("NPHI在泥岩段因束缚水偏高，气层与RHOB交会出现挖掘效应。", ["NPHI", "RHOB", "挖掘效应"])], [("NPHI", "挖掘效应", "指示")]),
    ("sec_15", "5.5 双侧向测井 DLL 解释", "双侧向测井 DLL 同步测量深侧向与浅侧向电阻率；油层表现高电阻率且深大于浅呈正差异，而低侵水层常呈深小于浅的负差异或重合低阻。", [("DLL", "测井方法", "双侧向聚焦电阻率测井")], [("DLL双侧向测井在油层呈正差异高阻，低侵水层常呈负差异。", ["DLL"])], []),
    ("sec_16", "5.6 感应测井 ILD 适用范围", "感应测井 ILD 通过电磁感应测量地层真电阻率 Rt，最适用于非导电油基泥浆井和淡水泥浆井的低中阻碎屑岩地层。", [("ILD", "测井方法", "深感应电阻率测井")], [("ILD适用于油基泥浆和淡水泥浆井，测量地层真电阻率Rt。", ["ILD"])], []),
    ("sec_17", "5.7 Archie 公式定量计算", "Archie 公式用于计算纯砂岩含水饱和度 Sw，关键经验参数包括岩性系数 a、胶结指数 m 与饱和度指数 n，结合地层水电阻率 Rw 与真电阻率 Rt 求解。", [("Archie公式", "解释方法", "含水饱和度经典模型")], [("Archie公式通过胶结指数m、饱和度指数n、Rw和Rt计算含水饱和度Sw。", ["Archie公式"])], []),
    ("sec_18", "5.8 冲洗带电阻率 Rxo 测井", "冲洗带电阻率 Rxo 测井表征紧邻井壁已被泥浆滤液充分置换的冲洗带电阻率，常与 ILD 真电阻率 Rt 联合识别可动烃。", [("Rxo", "测井曲线", "冲洗带电阻率")], [("Rxo表征泥浆滤液置换后的冲洗带电阻率，联合Rt判断可动油气。", ["Rxo", "ILD"])], [("Rxo", "ILD", "联合")]),
    ("sec_19", "6.1 微电阻率成像测井 FMI", "微电阻率成像测井 FMI 专门用于碳酸盐岩裂缝性储层识别，井壁被低阻泥浆充填的高导裂缝在图像上呈暗色正弦特征。", [("FMI成像测井", "测井方法", "全井眼微电阻率成像")], [("FMI成像测井识别碳酸盐岩裂缝，泥浆充填的高导缝呈暗色正弦异常。", ["FMI成像测井"])], []),
    ("sec_20", "7.1 声幅测井 CBL 固井评价", "声幅测井 CBL 用于检验固井质量，第一界面评价套管外壁与水泥环的胶结质量，第二界面评价水泥环与井壁地层的胶结质量。", [("CBL", "测井方法", "声幅固井质量测井")], [("CBL评价固井第一界面套管-水泥环与第二界面水泥环-地层胶结。", ["CBL"])], []),
    ("sec_21", "7.2 VDL 变密度测井配合", "变密度测井 VDL 记录全波列声波相位变化，通过观察连续平直套管波还是清晰地层波到时，辅助 CBL 识别自由套管段与串槽通道。", [("VDL", "测井方法", "声波变密度固井评价测井")], [("VDL通过对比套管波与地层波辅助CBL识别自由套管段。", ["VDL", "CBL"])], [("VDL", "CBL", "配合")]),
    ("sec_22", "8.1 水力压裂与陶粒支撑剂", "水力压裂采用微地震监测实时反演水力裂缝缝长、缝高与方位；并泵注高强度陶粒支撑剂在闭合压力下保持高导流通道。", [("水力压裂", "增产工艺", "人工造缝增产技术"), ("陶粒支撑剂", "压裂材料", "维持裂缝导流能力的颗粒")], [("微地震监测反演裂缝缝长和缝高，陶粒支撑剂提供高导流通道。", ["水力压裂", "陶粒支撑剂"])], [("水力压裂", "陶粒支撑剂", "泵注")]),
    ("sec_23", "8.2 聚能射孔与负压射孔", "射孔完井利用聚能射孔弹产生高速金属射流穿透套管与近井污染带形成渗流通道；负压射孔利用井筒低于地层压力差瞬间返排清除射孔压实带伤害。", [("负压射孔", "完井工艺", "低井底流压洁净射孔"), ("聚能射孔弹", "射孔器材", "金属射流穿孔弹药")], [("聚能射孔弹金属射流穿透污染带，负压射孔能自动清除射孔压实带。", ["负压射孔", "聚能射孔弹"])], [("负压射孔", "聚能射孔弹", "使用")]),
    ("sec_24", "8.3 钻井液滤失与油基泥浆", "钻井液滤失量过大导致侵入带水锁效应与黏土膨胀降低渗透率；在强水敏泥页岩地层优选油基钻井液以强力抑制水化分散和井壁垮塌。", [("油基钻井液", "工程流体", "连续相为油相的钻井液")], [("钻井液滤失过大会引发水锁和黏土膨胀，油基钻井液可有效抑制水化垮塌。", ["油基钻井液"])], []),
    ("sec_25", "9.1 盖层突破压力", "盖层岩石孔喉毛细管力决定了盖层突破压力，进而控制油气藏圈闭能够封闭的最大油气柱高度。", [("盖层突破压力", "地质参数", "非润湿相突破盖层的最小压力")], [("盖层突破压力由毛细管力决定，制约最大封盖油气柱高度。", ["盖层突破压力"])], []),
    ("sec_26", "9.2 断层泥比率 SGR 封闭性", "断层泥比率 SGR 定量反映断层带泥质涂抹程度，工程经验表明当 SGR 超过 20% 时断层通常具备良好侧向封闭性。", [("SGR", "地质参数", "断层泥比率")], [("断层泥比率SGR大于20%时通常指示断层具备良好侧向封闭性。", ["SGR"])], []),
    ("sec_27", "9.3 地层水矿化度与 Rw", "地层水矿化度直接决定地层水电阻率 Rw 的大小，只有准确测定 Rw 才能保障 Archie 公式计算含水饱和度结果的可靠性。", [("地层水电阻率", "物性参数", "符号Rw")], [("地层水矿化度决定Rw，Rw准确与否直接影响Archie公式饱和度解释。", ["地层水电阻率", "Archie公式"])], [("地层水电阻率", "Archie公式", "输入")]),
    ("sec_28", "9.4 自然电位测井 SP", "自然电位测井 SP 在渗透层当泥浆滤液电阻率高于地层水电阻率时呈现明显负异常，可有效划分储集渗透层并估算 Rw。", [("SP", "测井曲线", "自然电位曲线简称")], [("泥浆滤液矿化度低于地层水时SP在渗透层呈负异常。", ["SP"])], []),
    ("sec_29", "9.5 测井响应特征汇总表", "| 流体性质 | 电阻率(ILD/DLL) | 中子-密度交会 | 自然电位(SP) |\n| --- | --- | --- | --- |\n| 气层 | 明显高阻 | 反向包络明显(NPHI降、RHOB降) | 明显负异常 |\n| 油层 | 高电阻率 | 轻微交会或重合 | 明显负异常 |\n| 水层 | 低电阻率 | 基本重合 | 负异常或平直 |", [("气层响应", "解释结论", "高阻且中子密度反向包络"), ("油层响应", "解释结论", "高电阻率与负SP异常")], [("测井响应汇总表显示气层具高阻与中子密度反向包络交会，油层高阻负SP，水层低电阻率。", ["气层响应", "油层响应"])], []),
    ("sec_30", "10.1 抽油机平衡调整原则", "游梁式抽油机通过移动曲柄平衡块位置调整上下冲程电机电流均方差，消除减速箱净扭矩波动延长机械寿命。", [("游梁式抽油机", "采油设备", "有杆泵地面驱动装置")], [("抽油机通过调节平衡块消除扭矩波动，平衡上下冲程电流。", ["游梁式抽油机"])], []),
    ("sec_31", "10.2 采油树阀门功能体系", "井口采油树由主总闸阀负责紧急井口关断、清蜡闸阀配合清蜡钢丝作业、节流油嘴实现精准井口产量控制与稳压生产。", [("采油树", "井口设备", "油气井口控制阀组")], [("采油树总闸阀负责井口关断，节流油嘴用于产量控制。", ["采油树"])], []),
    ("sec_32", "10.3 电缆地层测试 MDT", "电缆地层测试 MDT 双封隔器模块通过精确建立沿井深地层压力梯度剖面确定油气水流体界面，并利用压降恢复反演地层有效流度。", [("MDT", "测试工具", "模块化电缆地层动态测试仪")], [("MDT利用压力梯度剖面识别流体界面并测算储层流度。", ["MDT"])], []),
]


SYNONYM_PAIRS = [
    ("测井方法", "核磁共振测井", "测井方法", "NMR", "英文缩写等价", 0.96),
    ("测井方法", "自然伽马测井", "测井曲线", "GR", "英文缩写等价", 0.96),
    ("设备", "潜油电泵", "设备", "ESP", "英文缩写等价", 0.96),
    ("测井方法", "声波时差测井", "测井曲线", "DT", "英文缩写等价", 0.96),
    ("测井方法", "密度测井", "测井曲线", "RHOB", "英文缩写等价", 0.96),
    ("地质参数", "断层泥比率", "地质参数", "SGR", "英文缩写等价", 0.96),
]

TOPIC_KEYWORDS = [
    "核磁共振测井", "自然伽马测井", "潜油电泵", "高压环形防喷器",
    "细砂岩", "声波时差测井", "密度测井", "Archie公式",
    "双侧向测井", "声幅测井", "水力压裂", "微电阻率成像测井",
    "FMI", "钻井液", "断层泥比率", "感应测井", "自然电位",
    "抽油机", "电缆地层测试", "聚能射孔", "测井响应特征汇总表", "油层",
]


class GroundedEvalLLM(BaseLLM):
    """Deterministic grounded responder strictly from retrieved prompt context."""

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 8192,
        response_format: dict | None = None,
    ) -> str:
        prompt = "\n".join(m.get("content", "") for m in messages)
        m_q = re.search(r"当前问题[:：]\s*(.+)", prompt)
        m_h = re.search(r"最近对话[:：](.*?)当前问题[:：]", prompt, re.DOTALL)
        q = (m_q.group(1).strip() if m_q else prompt).splitlines()[0]
        hist = m_h.group(1) if m_h else ""
        topic = ""
        for kw in TOPIC_KEYWORDS:
            if kw in hist:
                topic = kw
                break
        has_ref = any(p in q for p in ("它", "其", "该", "这", "其中", "那"))
        rewritten = f"{topic} {q}".strip() if (topic and has_ref) else q
        intent = "global" if any(w in q for w in ("总结", "梳理", "概括", "协同")) else "local"
        return json.dumps({"rewritten_query": rewritten, "intent": intent}, ensure_ascii=False)

    def extract_entities(self, text: str, chunk_id: str = "", chunk_preview: str = "") -> dict:
        return {"entities": [], "relations": []}

    def summarize(self, texts: list[str], query: str | None = None) -> str:
        return "\n".join(texts[:3])

    def answer(self, context: str, query: str) -> str:
        text = context or ""
        src_block = text.split("原文来源：", 1)[1] if "原文来源：" in text else ""
        entries = re.findall(r"(?m)^\[([^\]]+)\]\s*[^：\n]+：([\s\S]*?)(?=^\[[^\]]+\]\s|\Z)", src_block)
        if not entries:
            return "未在知识库中找到足够证据支持回答。"
        parts = []
        for cid, body in entries[:5]:
            clean = " ".join(
                line.strip()
                for line in body.splitlines()
                if line.strip() and not line.strip().startswith("[文档:")
            )
            if clean:
                parts.append(f"{clean} [{cid}]")
        return "\n".join(parts) if parts else "未在知识库中找到足够证据支持回答。"


def seed_corpus(graph: str, uri: str, user: str, password: str) -> None:
    client = Neo4jClient(uri, user, password, graph_name=graph)
    client.clear_graph()
    client.init_schema()
    builder = GraphBuilder(client)
    chunker = SmartChunker(target_tokens=300, min_tokens=40)

    chunks = []
    child_chunks = []
    entities = []
    relations = []
    facts = []

    for offset, (cid, section, body, ents, doc_facts, rels) in enumerate(CORPUS_SECTIONS, 1):
        chunks.append(
            {
                "chunk_id": cid,
                "text": body,
                "contextual_text": f"[文档: gate_b_well_logging_handbook.md | 章节: {section}]\n{body}",
                "source_doc": "gate_b_well_logging_handbook.md",
                "document_id": "gate_b_doc_1",
                "position": offset,
                "level": "parent",
                "section_path": section,
                "doc_version": 1,
                "is_active": True,
            }
        )
        _, kids = chunker.chunk_hierarchical(
            f"## {section}\n\n{body}",
            source_doc="gate_b_well_logging_handbook.md",
            child_target_tokens=90,
            child_overlap_tokens=15,
        )
        for j, k in enumerate(kids):
            child_chunks.append(
                {
                    "chunk_id": f"{cid}_child_{j}",
                    "text": k.text,
                    "contextual_text": k.contextual_text,
                    "source_doc": "gate_b_well_logging_handbook.md",
                    "document_id": "gate_b_doc_1",
                    "position": j + 1,
                    "level": "child",
                    "parent_chunk_id": cid,
                    "section_path": section,
                    "doc_version": 1,
                    "is_active": True,
                }
            )
        for name, etype, desc in ents:
            entities.append(
                {
                    "entity_id": make_entity_id(etype, name),
                    "name": name,
                    "type": etype,
                    "description": desc,
                    "aliases": [],
                    "chunk_id": cid,
                }
            )
        for stmt, f_ents in doc_facts:
            facts.append(
                {
                    "fact_id": make_fact_id(cid, stmt),
                    "statement": stmt,
                    "entities": f_ents,
                    "evidence": body[:160],
                    "chunk_id": cid,
                }
            )
        for src_n, tgt_n, rtype in rels:
            relations.append(
                {
                    "source": src_n,
                    "target": tgt_n,
                    "relation_type": rtype,
                    "evidence": body[:160],
                    "chunk_id": cid,
                }
            )

    builder.write_document(chunks, entities, relations, facts=facts, child_chunks=child_chunks)

    run_id = f"syn_eval_{uuid.uuid4().hex[:6]}"
    for t_a, n_a, t_b, n_b, reason, weight in SYNONYM_PAIRS:
        a_id = make_entity_id(t_a, n_a)
        b_id = make_entity_id(t_b, n_b)
        client.execute_write(
            "MATCH (a:Entity {entity_id: $a, graph: $graph}), (b:Entity {entity_id: $b, graph: $graph}) "
            "MERGE (a)-[r:SYNONYM_OF]->(b) SET r.weight = $w, r.reason = $reason, r.run_id = $run_id",
            {"a": a_id, "b": b_id, "graph": graph, "w": weight, "reason": reason, "run_id": run_id},
        )

    vec = VectorIndexManager(client, model_name=EMBEDDING_MODEL, device="cpu", offline_mode=True, versioned_index=True)
    vec.create_index()
    vec.create_chunk_and_fact_indexes()
    vec.embed_and_update_entities()
    vec.embed_and_update_chunks()
    vec.embed_and_update_facts()
    client.run("CALL db.awaitIndexes(60)")
    client.close()


def _citation_precision(res: dict) -> float:
    if res.get("retrieval_status") in ("citation_missing", "faithfulness_failed"):
        return 0.0
    answer = res.get("answer", "")
    sources = res.get("sources") or []
    valid_ids = {s.get("chunk_id") for s in sources if s.get("chunk_id")}
    cited = re.findall(r"\[([^\]]+)\]", answer)
    if not cited:
        return 0.0
    hits = sum(1 for c in cited if c in valid_ids)
    return hits / len(cited)


def _faithfulness_ok(res: dict) -> bool:
    if res.get("retrieval_status") == "faithfulness_failed":
        return False
    claims = res.get("claims")
    if isinstance(claims, list) and claims:
        return all(c.get("faithful", False) for c in claims)
    return bool(res.get("sources"))


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    graph = f"gate_b_100q_{uuid.uuid4().hex[:8]}"
    settings = Settings("config.yaml")
    uri = settings.neo4j.get("uri", "bolt://localhost:7687")
    user = settings.neo4j.get("user", "neo4j")
    password = settings.neo4j.get("password", "")
    seed_corpus(graph, uri, user, password)

    settings.neo4j["graph"] = graph
    settings.embedding["model_name"] = EMBEDDING_MODEL
    settings.embedding["device"] = "cpu"
    settings.embedding["offline_mode"] = True
    settings.embedding["versioned_index"] = True
    settings.reranker["enabled"] = True
    settings.reranker["model_name"] = RERANKER_MODEL
    settings.reranker["device"] = "cpu"
    settings.retrieval["enable_query_rewrite"] = True
    settings.retrieval["faithfulness_check"] = True
    settings.retrieval["reranker_threshold"] = 0.25

    llm = GroundedEvalLLM()
    pipeline = QueryPipeline(settings, llm=llm)
    t_start = time.perf_counter()

    try:
        ans_recall_hits = 0
        ans_cit_precisions = []
        ans_faith_hits = 0
        ans_term_hits = 0
        ans_failures = []

        for item in dataset["answerable"]:
            res = pipeline.ask(item["query"], intent=item.get("intent") or "local")
            assert res.get("reranker_mode") == "cross_encoder" and not res.get("reranker_degraded"), (
                f"Real bge-reranker-base not active on {item['id']}: {res.get('reranker_mode')} / {res.get('reranker_degraded')} "
                f"status={res.get('retrieval_status')} err={res.get('error_code')} ans={res.get('answer')}"
            )
            retrieved_cids = {s.get("chunk_id") for s in res.get("sources", []) if s.get("chunk_id")}
            hit_cid = bool(retrieved_cids & set(item["expected_cids"]))
            ans_text = res.get("answer", "")
            hit_terms = all(t.lower() in ans_text.lower() for t in item.get("required_terms", []))
            if hit_cid:
                ans_recall_hits += 1
            else:
                ans_failures.append({"id": item["id"], "query": item["query"], "got_cids": list(retrieved_cids), "expected": item["expected_cids"], "status": res.get("retrieval_status")})
            if hit_terms:
                ans_term_hits += 1
            ans_cit_precisions.append(_citation_precision(res))
            if _faithfulness_ok(res):
                ans_faith_hits += 1

        abstain_hits = 0
        abstain_failures = []
        for item in dataset["unanswerable"]:
            res = pipeline.ask(item["query"], intent="local")
            status = res.get("retrieval_status", "")
            ans = res.get("answer", "")
            abstained = status in ("no_evidence", "insufficient_evidence", "no_paths", "filtered") or "未找到" in ans or "不足" in ans or "无法回答" in ans or "拒答保护" in ans
            if abstained:
                abstain_hits += 1
            else:
                abstain_failures.append({"id": item["id"], "query": item["query"], "status": status, "sources": len(res.get("sources", []))})

        mt_recall_hits = 0
        mt_total_turns = 0
        mt_final_term_hits = 0
        mt_failures = []
        for conv in dataset["multi_turn"]:
            cm = ConversationManager()
            for t_idx, turn in enumerate(conv["turns"]):
                mt_total_turns += 1
                rw = cm.rewrite_query(turn["query"], llm=llm)
                rewritten_q = rw["rewritten_query"]
                res = pipeline.ask(
                    rewritten_q,
                    conversation_context=cm.recent_context,
                    intent=rw.get("intent", "local"),
                )
                retrieved_cids = {s.get("chunk_id") for s in res.get("sources", []) if s.get("chunk_id")}
                if retrieved_cids & set(turn["expected_cids"]):
                    mt_recall_hits += 1
                else:
                    mt_failures.append({"id": f"{conv['id']}_t{t_idx+1}", "rewritten": rewritten_q, "got": list(retrieved_cids), "expected": turn["expected_cids"], "status": res.get("retrieval_status")})
                if t_idx == len(conv["turns"]) - 1:
                    ans = res.get("answer", "")
                    if all(t.lower() in ans.lower() for t in turn.get("required_terms", [])):
                        mt_final_term_hits += 1
                turn_entities = [kw for kw in TOPIC_KEYWORDS if kw in rewritten_q or kw in res.get("answer", "")]
                cm.add_turn(turn["query"], res.get("answer", ""), turn_entities)

        recall_at_10 = (ans_recall_hits + mt_recall_hits) / (len(dataset["answerable"]) + mt_total_turns)
        abstain_acc = abstain_hits / len(dataset["unanswerable"])
        cit_prec = sum(ans_cit_precisions) / len(ans_cit_precisions)
        faithfulness = ans_faith_hits / len(dataset["answerable"])
        elapsed = time.perf_counter() - t_start

        summary = {
            "total_items": len(dataset["answerable"]) + len(dataset["unanswerable"]) + len(dataset["multi_turn"]),
            "total_queries_executed": len(dataset["answerable"]) + len(dataset["unanswerable"]) + mt_total_turns,
            "answerable_recall": round(ans_recall_hits / len(dataset["answerable"]), 4),
            "multi_turn_recall": round(mt_recall_hits / mt_total_turns, 4),
            "overall_recall_at_10": round(recall_at_10, 4),
            "abstain_accuracy": round(abstain_acc, 4),
            "citation_precision": round(cit_prec, 4),
            "faithfulness": round(faithfulness, 4),
            "answerable_term_rate": round(ans_term_hits / len(dataset["answerable"]), 4),
            "multi_turn_final_term_rate": round(mt_final_term_hits / len(dataset["multi_turn"]), 4),
            "elapsed_sec": round(elapsed, 2),
            "ans_failures": ans_failures[:5],
            "abstain_failures": abstain_failures[:5],
            "mt_failures": mt_failures[:5],
        }
        print("EVAL_GATE_B_100Q_RESULT", json.dumps(summary, ensure_ascii=False))

        assert recall_at_10 >= 0.85, f"Recall@10 {recall_at_10} < 0.85: {ans_failures[:3]} {mt_failures[:3]}"
        assert abstain_acc >= 0.90, f"Abstain Accuracy {abstain_acc} < 0.90: {abstain_failures[:5]}"
        assert cit_prec >= 0.92, f"Citation Precision {cit_prec} < 0.92"
        assert faithfulness >= 0.90, f"Faithfulness {faithfulness} < 0.90"
    finally:
        pipeline.close()
        cleanup = Neo4jClient(uri, user, password, graph_name=graph)
        cleanup.clear_graph()
        cleanup.close()


if __name__ == "__main__":
    main()
