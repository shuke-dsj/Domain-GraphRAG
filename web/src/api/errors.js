export const ERROR_CODES = [
  'CONFIG_ERROR',
  'INPUT_ERROR',
  'AUTH_FORBIDDEN',
  'CONFLICT_VERSION_MISMATCH',
  'OCR_FAILED',
  'LLM_TIMEOUT',
  'LLM_RATE_LIMIT',
  'LLM_SCHEMA_ERROR',
  'NEO4J_UNAVAILABLE',
  'INDEX_DIMENSION_MISMATCH',
  'INDEX_NOT_READY',
  'RETRIEVAL_EMPTY',
  'RETRIEVAL_FILTERED',
  'CITATION_MISSING',
  'RECOVERY_FAILED',
  'INTERNAL_ERROR',
];

export const ERROR_CODE_GUIDE = {
  CONFIG_ERROR: {
    title: '系统配置异常',
    guidance: '请前往「系统状态」检查 LLM base_url、模型名称或设备配置。',
    retryable: false,
    actionLabel: '前往系统状态',
    actionRoute: 'status',
  },
  INPUT_ERROR: {
    title: '输入格式不符合要求',
    guidance: '请检查输入长度、文件后缀或编码格式后重新提交。',
    retryable: false,
  },
  AUTH_FORBIDDEN: {
    title: '认证或权限受限',
    guidance: '请核查 .env 中的 LLM_API_KEY 是否有效，并确认 config.yaml 的 llm.base_url / default_model 匹配。',
    retryable: false,
  },
  CONFLICT_VERSION_MISMATCH: {
    title: '文档指纹或版本冲突',
    guidance: '检测到契约指纹变更，请使用「替换版本 (V1→V2)」重新构建。',
    retryable: false,
  },
  OCR_FAILED: {
    title: '文档解析 / OCR 失败',
    guidance: 'PDF 解析子进程异常，请检查 Tesseract 环境或尝试文本上传。',
    retryable: false,
  },
  LLM_TIMEOUT: {
    title: '大模型响应超时',
    guidance: '上游推理服务响应较慢，可稍后直接点击重试。',
    retryable: true,
  },
  LLM_RATE_LIMIT: {
    title: '大模型触发限流 (429)',
    guidance: '并发请求已达上限，请等待几秒后重试。',
    retryable: true,
  },
  LLM_SCHEMA_ERROR: {
    title: '结构化抽取格式校验失败',
    guidance: '模型输出未通过 Schema 约束，可调整输入块大小或重试任务。',
    retryable: false,
  },
  NEO4J_UNAVAILABLE: {
    title: 'Neo4j 图数据库不可用',
    guidance: '请确认 Neo4j 实例已启动且端口与凭证正确。',
    retryable: true,
    actionLabel: '查看系统探针',
    actionRoute: 'status',
  },
  INDEX_DIMENSION_MISMATCH: {
    title: '向量索引维度不匹配',
    guidance: '当前嵌入模型维度与 Neo4j 索引不一致，请检查状态页并在后端重建索引。',
    retryable: false,
    actionLabel: '诊断维度冲突',
    actionRoute: 'status',
  },
  INDEX_NOT_READY: {
    title: '向量索引尚未就绪',
    guidance: '三类版本化向量索引未全部 ONLINE，请先完成入库或等待索引构建完成。',
    retryable: false,
    actionLabel: '查看索引状态',
    actionRoute: 'status',
  },
  RETRIEVAL_EMPTY: {
    title: '未检索到相关证据',
    guidance: '知识库中暂无匹配原文，请尝试调整关键词或先上传对应文档。',
    retryable: false,
  },
  RETRIEVAL_FILTERED: {
    title: '相关性低于安全阈值',
    guidance: '重排序分值未达阈值，系统已触发保护性拒答以避免编造结论。',
    retryable: false,
  },
  CITATION_MISSING: {
    title: '引用或忠实度校验未通过',
    guidance: '部分生成表述缺少有效原文标注或与数值依据冲突，已被门禁拦截。',
    retryable: false,
  },
  RECOVERY_FAILED: {
    title: '断点恢复校验失败',
    guidance: '入库断点损坏或与当前配置不兼容，请执行全量重跑或替换更新。',
    retryable: false,
  },
  INTERNAL_ERROR: {
    title: '服务内部异常',
    guidance: '请复制下方 Trace ID 联系管理员查看服务端运行日志。',
    retryable: false,
  },
};

export function describeError(err) {
  const code = err?.errorCode || '';
  const meta = ERROR_CODE_GUIDE[code];
  if (meta) {
    return {
      errorCode: code,
      title: meta.title,
      message: err?.detail || err?.message || meta.title,
      guidance: meta.guidance,
      retryable: typeof err?.retryable === 'boolean' ? err.retryable : meta.retryable,
      actionLabel: meta.actionLabel || '',
      actionRoute: meta.actionRoute || '',
      traceId: err?.traceId || '',
    };
  }
  return {
    errorCode: 'UNKNOWN_ERROR',
    title: '请求未能完成',
    message: err?.detail || err?.message || '请检查网络连接或后端服务状态',
    guidance: '可尝试刷新页面或查看系统状态探针。',
    retryable: Boolean(err?.retryable),
    actionLabel: '',
    actionRoute: '',
    traceId: err?.traceId || '',
  };
}
