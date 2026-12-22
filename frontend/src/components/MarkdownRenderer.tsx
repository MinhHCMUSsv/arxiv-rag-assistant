import { memo, useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

interface MarkdownRendererProps {
  content: string;
  onCitationClick?: (arxivId: string) => void;
  compact?: boolean;
}

const CITATION_LINK_RE = /\[(arXiv:(\d{4}\.\d{4,5})[^\]]*)\]/g;
const REMARK_PLUGINS = [remarkGfm];
const IDENTITY_URL = (url: string) => url;

/**
 * Turns inline `[arXiv:2310.11511, Sec. 4, p.8]` into standard Markdown links
 * using a custom `cite://` scheme intercepted cleanly by ReactMarkdown.
 */
function preprocessCitations(markdown: string): string {
  return markdown.replace(CITATION_LINK_RE, (_match, label: string, arxivId: string) => {
    return `[${label}](cite://${arxivId})`;
  });
}

export const MarkdownRenderer = memo(function MarkdownRenderer({
  content,
  onCitationClick,
  compact = false,
}: MarkdownRendererProps) {
  const prepared = useMemo(() => preprocessCitations(content), [content]);

  const components = useMemo(
    () => ({
      a: ({ href, children }: { href?: string; children?: React.ReactNode }) => {
        if (href && href.startsWith("cite://")) {
          const arxivId = href.replace("cite://", "");
          return (
            <button
              type="button"
              onClick={() => onCitationClick?.(arxivId)}
              className="mx-0.5 inline-flex items-baseline rounded-btn bg-light-ash px-1.5 py-0.5 font-mono text-[11.5px] font-medium text-carbon transition-colors duration-330 ease-tesla hover:bg-electric hover:text-white"
              title={`Inspect source chunk from arXiv:${arxivId}`}
            >
              {children}
            </button>
          );
        }
        return (
          <a
            href={href}
            target="_blank"
            rel="noreferrer"
            className="border-b border-pale-silver text-carbon transition-colors duration-330 ease-tesla hover:border-electric hover:text-electric"
          >
            {children}
          </a>
        );
      },
      table: ({ children }: { children?: React.ReactNode }) => (
        <div className="my-3 overflow-x-auto">
          <table>{children}</table>
        </div>
      ),
    }),
    [onCitationClick]
  );

  return (
    <div className={`markdown-body ${compact ? "text-[12.5px] leading-[1.55]" : ""}`}>
      <ReactMarkdown
        remarkPlugins={REMARK_PLUGINS}
        urlTransform={IDENTITY_URL}
        components={components}
      >
        {prepared}
      </ReactMarkdown>
    </div>
  );
});

export default MarkdownRenderer;
