import type { ComponentProps } from "react";
import ReactMarkdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Citation } from "../api/responses";
import { CITE_SCHEME, chipLabel, citationIdFromHref, linkifyCitations } from "../lib/citations";
import { CitationChip } from "./CitationChip";

interface Props {
  text: string;
  citations: Citation[];
  activeChunkId: string | null;
  onOpenCitation: (c: Citation) => void;
}

type El<T extends keyof React.JSX.IntrinsicElements> = Omit<ComponentProps<T>, "ref" | "node">;

/**
 * Answer renderer. Raw HTML in the text is NOT interpreted (react-markdown escapes it), and only the
 * `cite:` scheme plus ordinary http(s)/mailto links survive URL sanitising.
 */
export function Markdown({ text, citations, activeChunkId, onOpenCitation }: Props) {
  return (
    <div className="space-y-3 text-sm leading-relaxed text-neutral-800">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        urlTransform={(url) => (url.startsWith(CITE_SCHEME) ? url : defaultUrlTransform(url))}
        components={{
          a: ({ href, children, node: _n, ...rest }: El<"a"> & { node?: unknown }) => {
            const id = citationIdFromHref(href);
            if (id !== null) {
              const c = citations.find((x) => x.citation_id === id);
              return c ? <CitationChip citation={c} label={chipLabel(id, citations)} active={activeChunkId === c.chunk_id} onOpen={onOpenCitation} /> : null;
            }
            return (
              <a {...rest} href={href} target="_blank" rel="noopener noreferrer" className="text-accent-700 underline underline-offset-2">
                {children}
              </a>
            );
          },
          h1: (p: El<"h1">) => <h3 {...p} className="mt-4 text-base font-semibold text-neutral-900" />,
          h2: (p: El<"h2">) => <h3 {...p} className="mt-4 text-base font-semibold text-neutral-900" />,
          h3: (p: El<"h3">) => <h4 {...p} className="mt-3 text-sm font-semibold text-neutral-900" />,
          h4: (p: El<"h4">) => <h5 {...p} className="mt-3 text-sm font-semibold text-neutral-900" />,
          ul: (p: El<"ul">) => <ul {...p} className="list-disc space-y-1 pl-5" />,
          ol: (p: El<"ol">) => <ol {...p} className="list-decimal space-y-1 pl-5" />,
          blockquote: (p: El<"blockquote">) => <blockquote {...p} className="rounded-r border-l-4 border-amber-500 bg-amber-50 px-3 py-2 text-amber-900" />,
          code: (p: El<"code">) => <code {...p} className="rounded bg-neutral-100 px-1 py-0.5 font-mono text-[0.85em]" />,
          pre: (p: El<"pre">) => <pre {...p} className="overflow-x-auto rounded bg-neutral-100 p-3 font-mono text-xs" />,
          table: (p: El<"table">) => (
            <div className="overflow-x-auto">
              <table {...p} className="min-w-full border-collapse text-left text-xs" />
            </div>
          ),
          th: (p: El<"th">) => <th {...p} className="border border-neutral-200 bg-neutral-50 px-2 py-1 font-semibold" />,
          td: (p: El<"td">) => <td {...p} className="border border-neutral-200 px-2 py-1 align-top" />,
        }}
      >
        {linkifyCitations(text, citations)}
      </ReactMarkdown>
    </div>
  );
}
