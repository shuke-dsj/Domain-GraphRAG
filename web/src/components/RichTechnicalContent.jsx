import React, { useMemo } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeRaw from 'rehype-raw';
import rehypeSanitize, { defaultSchema } from 'rehype-sanitize';
import rehypeKatex from 'rehype-katex';

const SANITIZE_SCHEMA = {
  ...defaultSchema,
  tagNames: [
    ...(defaultSchema.tagNames || []),
    'table',
    'thead',
    'tbody',
    'tr',
    'th',
    'td',
    'sup',
    'sub',
    'br',
    'span',
    'div',
  ],
  attributes: {
    ...defaultSchema.attributes,
    th: [...(defaultSchema.attributes?.th || []), 'rowSpan', 'colSpan', 'align'],
    td: [...(defaultSchema.attributes?.td || []), 'rowSpan', 'colSpan', 'align'],
    span: [...(defaultSchema.attributes?.span || []), ['className']],
    div: [...(defaultSchema.attributes?.div || []), ['className']],
    code: [...(defaultSchema.attributes?.code || []), ['className']],
  },
};

function rehypeInlineMathInHtml() {
  const mathTokenRe = /(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$)/g;

  const visit = (node) => {
    if (!node || !Array.isArray(node.children)) return;
    if (
      node.type === 'element' &&
      (node.tagName === 'code' ||
        node.tagName === 'pre' ||
        (Array.isArray(node.properties?.className) &&
          node.properties.className.some((c) => String(c).includes('math'))))
    ) {
      return;
    }

    const nextChildren = [];
    for (const child of node.children) {
      if (child.type === 'text' && child.value && child.value.includes('$')) {
        let last = 0;
        let match;
        mathTokenRe.lastIndex = 0;
        while ((match = mathTokenRe.exec(child.value)) !== null) {
          if (match.index > last) {
            nextChildren.push({ type: 'text', value: child.value.slice(last, match.index) });
          }
          const raw = match[1];
          const isDisplay = raw.startsWith('$$') && raw.endsWith('$$');
          const expr = (isDisplay ? raw.slice(2, -2) : raw.slice(1, -1)).trim();
          nextChildren.push({
            type: 'element',
            tagName: isDisplay ? 'div' : 'span',
            properties: {
              className: isDisplay ? ['math', 'math-display'] : ['math', 'math-inline'],
            },
            children: [{ type: 'text', value: expr }],
          });
          last = match.index + raw.length;
        }
        if (last === 0) {
          nextChildren.push(child);
        } else {
          if (last < child.value.length) {
            nextChildren.push({ type: 'text', value: child.value.slice(last) });
          }
        }
      } else {
        visit(child);
        nextChildren.push(child);
      }
    }
    node.children = nextChildren;
  };

  return (tree) => {
    visit(tree);
  };
}

export function preprocessTechnicalContent(raw = '') {
  if (!raw) return '';
  let text = String(raw);
  text = text.replace(
    /<!--\s*IMAGE ANALYSIS BEGIN\s*-->([\s\S]*?)<!--\s*IMAGE ANALYSIS END\s*-->/g,
    (_m, body) => `\n> **图表解析摘要**\n>\n> ${String(body).trim().replace(/\n+/g, '\n> ')}\n`
  );
  text = text.replace(/\\\(([\s\S]*?)\\\)/g, (_m, inner) => `$${inner.trim()}$`);
  text = text.replace(/\\\[([\s\S]*?)\\\]/g, (_m, inner) => `\n$$\n${inner.trim()}\n$$\n`);
  text = text.replace(/\$\s+([^$\n]+?)\s+\$/g, '$$$1$$');
  // 清洗已处于 $...$ 内部但残留未闭合 \(\) 导致的 KaTeX 报错（如 "$X\\( K_{V}=...$"）
  text = text.replace(/\$([^$\n]+)\$/g, (_m, inner) => {
    const cleaned = inner.replace(/\\\(/g, ' ').replace(/\\\)/g, ' ');
    return `$${cleaned}$`;
  });
  text = text
    .split('\n')
    .map((line) => {
      const trimmed = line.trim();
      if (
        trimmed &&
        !trimmed.includes('$') &&
        !trimmed.startsWith('<') &&
        /\\(frac|sqrt|Delta|zeta|rho|theta|alpha|beta|tag)\b/.test(trimmed) &&
        !/[\u4e00-\u9fff]{6,}/.test(trimmed)
      ) {
        return `$$${trimmed}$$`;
      }
      return line;
    })
    .join('\n');
  return text;
}

export function RichTechnicalContent({
  content = '',
  components = undefined,
  className = 'markdown-body',
}) {
  const prepared = useMemo(() => preprocessTechnicalContent(content), [content]);
  const mergedComponents = useMemo(
    () => ({
      table: ({ children, ...rest }) => (
        <div className="md-table-wrap">
          <table {...rest}>{children}</table>
        </div>
      ),
      ...(components || {}),
    }),
    [components]
  );

  return (
    <div className={className}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[
          rehypeRaw,
          [rehypeSanitize, SANITIZE_SCHEMA],
          rehypeInlineMathInHtml,
          [rehypeKatex, { strict: false, throwOnError: false }],
        ]}
        components={mergedComponents}
      >
        {prepared}
      </ReactMarkdown>
    </div>
  );
}
