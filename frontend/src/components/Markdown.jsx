// Small markdown renderer for agent answers. It builds React elements, never HTML strings, so
// text from a model or a dataset cannot inject markup. Links are shown as text on purpose.
function inline(text) {
  return text.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*\s][^*]*\*)/g).map((part, i) => {
    if (part.startsWith('`') && part.length > 2) return <code key={i} className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[0.85em]">{part.slice(1, -1)}</code>
    if (part.startsWith('**') && part.length > 4) return <strong key={i} className="font-semibold text-slate-900">{part.slice(2, -2)}</strong>
    if (part.startsWith('*') && part.length > 2) return <em key={i}>{part.slice(1, -1)}</em>
    return part
  })
}

const cells = (line) => line.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim())
const START = /^(```|#{1,6}\s|\s*[-*]\s|\s*\d+[.)]\s|>|\|)/

export default function Markdown({ text }) {
  const lines = (text || '').split('\n')
  const out = []
  let i = 0
  while (i < lines.length) {
    const line = lines[i]
    if (line.startsWith('```')) {
      const body = []
      for (i++; i < lines.length && !lines[i].startsWith('```'); i++) body.push(lines[i])
      i++
      out.push(<pre key={i} className="overflow-auto rounded-lg bg-slate-900 p-3 font-mono text-xs text-slate-100">{body.join('\n')}</pre>)
    } else if (/^#{1,6}\s/.test(line)) {
      out.push(<div key={i} role="heading" aria-level={3} className="pt-1 font-semibold text-slate-900">{inline(line.replace(/^#+\s/, ''))}</div>); i++
    } else if (line.trim().startsWith('|') && /^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i + 1] || '')) {
      const head = cells(line), rows = []
      for (i += 2; i < lines.length && lines[i].trim().startsWith('|'); i++) rows.push(cells(lines[i]))
      out.push(<div key={i} className="overflow-auto rounded-lg border border-slate-200"><table className="min-w-full text-sm">
        <thead className="bg-slate-50 text-left"><tr>{head.map((h, j) => <th key={j} className="px-3 py-1.5 font-semibold">{inline(h)}</th>)}</tr></thead>
        <tbody>{rows.map((r, k) => <tr key={k} className="border-t border-slate-100">{r.map((c, j) => <td key={j} className="px-3 py-1.5">{inline(c)}</td>)}</tr>)}</tbody></table></div>)
    } else if (/^\s*([-*]|\d+[.)])\s/.test(line)) {
      const ordered = /^\s*\d/.test(line), items = []
      for (; i < lines.length && /^\s*([-*]|\d+[.)])\s/.test(lines[i]); i++) items.push(lines[i].replace(/^\s*([-*]|\d+[.)])\s/, ''))
      const List = ordered ? 'ol' : 'ul'
      out.push(<List key={i} className={`space-y-1 pl-5 ${ordered ? 'list-decimal' : 'list-disc'}`}>{items.map((t, j) => <li key={j}>{inline(t)}</li>)}</List>)
    } else if (line.startsWith('>')) {
      out.push(<blockquote key={i} className="border-l-2 border-amber-300 pl-3 text-slate-600">{inline(line.replace(/^>\s?/, ''))}</blockquote>); i++
    } else if (!line.trim()) {
      i++
    } else {
      const para = [line]
      for (i++; i < lines.length && lines[i].trim() && !START.test(lines[i]); i++) para.push(lines[i])
      out.push(<p key={i}>{inline(para.join(' '))}</p>)
    }
  }
  return <div className="space-y-2.5 text-[15px] leading-relaxed text-slate-700">{out}</div>
}
