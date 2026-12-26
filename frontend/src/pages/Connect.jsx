import { Check, Copy, Plug } from 'lucide-react'
import { useEffect, useState } from 'react'
import { ErrorBox, PageHeader, Spinner } from '../components/ui'
import { api } from '../services/api'

function Command({ children }) {
  const [copied, setCopied] = useState(false)
  const copy = () => navigator.clipboard.writeText(children).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500) }).catch(() => {})
  return (
    <div className="flex items-start gap-2 rounded-xl bg-slate-900 p-3">
      <pre className="min-w-0 flex-1 overflow-auto font-mono text-xs leading-relaxed text-slate-100">{children}</pre>
      <button aria-label="Copy" className="rounded p-1 text-slate-400 hover:text-white" onClick={copy}>{copied ? <Check size={15} /> : <Copy size={15} />}</button>
    </div>
  )
}

const RISK = { read: ['Looks only', 'bg-slate-100 text-slate-600'], write: ['Creates files or datasets', 'bg-blue-50 text-blue-700'], execute: ['Asks you first', 'bg-amber-50 text-amber-800'] }

export default function Connect() {
  const [config, setConfig] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => { api.agentConfig().then(setConfig).catch(setError) }, [])
  return (
    <div>
      <PageHeader title="Connect apps" icon={Plug} subtitle="Use QueryMind's tools from Claude, Cursor, VS Code and other apps that support MCP" />
      <ErrorBox error={error} />
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="min-w-0 space-y-5">
          {[['Claude Desktop', 'Adds QueryMind to its settings and keeps a backup. Restart Claude Desktop afterwards.', 'querymind connect claude-desktop --folder "C:\\path\\to\\your\\data"'],
            ['Claude Code', 'Prints the command to run.', 'querymind connect claude-code'],
            ['Cursor, VS Code and others', 'Prints the settings to paste.', 'querymind connect cursor'],
          ].map(([name, note, command]) => <div key={name}><h2 className="font-semibold text-slate-900">{name}</h2><p className="mb-2 text-sm text-slate-600">{note}</p><Command>{command}</Command></div>)}
          {config?.local_mode && <div><h2 className="font-semibold text-slate-900">By web address</h2><p className="mb-2 text-sm text-slate-600">For apps on this computer that connect over HTTP, while QueryMind is open.</p><Command>{`${window.location.origin}/mcp`}</Command></div>}
          <p className="text-sm text-slate-600">Apps can read only the folders you name with <code className="font-mono text-xs">--folder</code>. Running Python, downloading links and deleting datasets are left out unless you add <code className="font-mono text-xs">--allow-execute</code> to the server command.</p>
        </section>
        <section>
          <h2 className="mb-2 font-semibold text-slate-900">Tools{config && ` (${config.tools.length})`}</h2>
          {!config ? !error && <Spinner label="Loading…" /> : (
            <ul className="card divide-y divide-slate-100">{config.tools.map((t) => (
              <li key={t.name} className="p-3"><div className="flex items-center justify-between gap-2"><code className="font-mono text-sm text-slate-800">{t.name}</code><span className={`badge shrink-0 ${RISK[t.risk][1]}`}>{RISK[t.risk][0]}</span></div>
                <p className="mt-0.5 text-xs text-slate-500">{t.description.split('. ')[0].replace(/\.$/, '')}.</p></li>))}</ul>)}
        </section>
      </div>
    </div>
  )
}
