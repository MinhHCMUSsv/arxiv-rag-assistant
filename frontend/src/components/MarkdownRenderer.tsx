import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

interface MarkdownRendererProps {
  content: string;
  onCitationClick?: (arxivId: string) => void;
}

const CITATION_LINK_RE = /\[(arXiv:(\d{4}\.\d{4,5})[^\]]*)\]/g;

/**
 * Turns inline `[arXiv:2310.11511, Sec. 4, p.8]` into standard Markdown links
 * using a custom `cite://` scheme intercepted cleanly by ReactMarkdown.
 */
function preprocessCitations(markdown: string): string {
  return markdown.replace(CITATION_LINK_RE, (_match, label: string, arxivId: string) => {
    return `[${label}](cite://${arxivId})`;
  });
}

export function MarkdownRenderer({ content, onCitationClick }: MarkdownRendererProps) {
  const prepared = preprocessCitations(content);

  return (
    <div className="markdown-body">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        urlTransform={(url) => url}
        components={{
          a: ({ href, children }) => {
            if (href && href.startsWith("cite://")) {
              const arxivId = href.replace("cite://", "");
              return (
                <button
                  type="button"
                  onClick={() => onCitationClick?.(arxivId)}
                  className="mx-0.5 inline-flex items-center rounded-btn bg-light-ash px-1.5 py-0.5 font-mono text-[12px] font-medium text-electric transition-colors duration-330 ease-tesla hover:bg-electric hover:text-white"
                  title={`Inspect source chunk from arXiv:${arxivId}`}
                >
                  [{children}]
                </button>
              );
            }
            return (
              <a
                href={href}
                target="_blank"
                rel="noreferrer"
                className="text-electric underline-offset-2 transition-colors duration-330 ease-tesla hover:underline"
              >
                {children}
              </a>
            );
          },
          table: ({ children }) => (
            <div className="my-3 overflow-x-auto">
              <table>{children}</table>
            </div>
          ),
        }}
      >
        {prepared}
      </ReactMarkdown>
    </div>
  );
}
