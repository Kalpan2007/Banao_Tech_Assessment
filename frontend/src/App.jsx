import { useEffect, useState } from 'react'
import { DEMOS, EMPTY } from './demos.js'

const rs = (x) => `Rs ${Math.round(x).toLocaleString('en-IN')}`
const LABELS = {
  claim_id: 'Claim ID', submitted_at: 'Submitted at', partner_id: 'Partner ID', sku: 'Product (SKU)',
  product_serial: 'Product serial', days_since_purchase: 'Days since purchase', claim_amount_inr: 'Claim amount',
  photo_attached: 'Photo attached', partner_inspected: 'Inspected by the partner', claim_description: 'Fault description',
  inspector_note: 'Inspector note', customer_prior_claims: "Customer's earlier claims",
}
const BAND = {
  low: 'bg-emerald-100 text-emerald-800 ring-emerald-200',
  medium: 'bg-amber-100 text-amber-800 ring-amber-200',
  high: 'bg-rose-100 text-rose-800 ring-rose-200',
}

// Turn form strings into the JSON the API expects (numbers as numbers, blanks as null).
function toPayload(form) {
  return {
    ...form,
    claim_id: form.claim_id || null,
    inspector_note: form.inspector_note || null,
    days_since_purchase: form.days_since_purchase === '' ? null : Number(form.days_since_purchase),
    claim_amount_inr: form.claim_amount_inr === '' ? null : Number(form.claim_amount_inr),
    customer_prior_claims: form.customer_prior_claims === '' ? null : Number(form.customer_prior_claims),
    submitted_at: form.submitted_at || null,
  }
}

function Field({ label, children, hint }) {
  return (
    <label className="block">
      <span className="field-label">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-slate-500">{hint}</span>}
    </label>
  )
}

export default function App() {
  const [meta, setMeta] = useState(null)
  const [metaError, setMetaError] = useState('')
  const [form, setForm] = useState(EMPTY)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    fetch('/meta')
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`status ${r.status}`))))
      .then(setMeta)
      .catch(() => setMetaError('Could not load the product list from the scoring service. Is the server running?'))
  }, [])

  const set = (key) => (e) => setForm({ ...form, [key]: e.target.value })

  function loadDemo(demo) {
    setForm({ ...EMPTY, ...demo.claim })
    setResult(null)
    setError(null)
  }

  async function submit(e) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      const r = await fetch('/score', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(toPayload(form)),
      })
      const body = await r.json().catch(() => ({}))
      if (!r.ok) {
        setError({ message: body.detail || `The scoring service returned an error (${r.status}).`, fields: body.errors || [] })
      } else {
        setResult(body)
      }
    } catch {
      setError({ message: 'Could not reach the scoring service. Please check that the server is running and try again.', fields: [] })
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="mx-auto max-w-6xl px-4 py-6 sm:py-10">
      <header className="mb-6 flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">Kestrel claim check</h1>
          <p className="text-sm text-slate-600">
            Score one warranty claim before paying it: how likely it is to be fraud, and whether a check is worth it.
          </p>
        </div>
        {meta && (
          <div className="text-xs text-slate-500 sm:text-right">
            <div>Model {meta.model_version} · fraud results known up to {meta.fraud_results_known_up_to}</div>
            <div className={meta.history_loaded ? 'text-emerald-700' : 'text-amber-700'}>
              {meta.history_loaded ? 'Outlet history loaded' : 'Outlet history not loaded: claim details only'}
            </div>
          </div>
        )}
      </header>

      {metaError && <div className="mb-4 rounded-md border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900">{metaError}</div>}

      <div className="grid gap-6 lg:grid-cols-5">
        <form onSubmit={submit} className="card lg:col-span-3" noValidate>
          <div className="mb-4 flex flex-wrap items-center gap-2">
            <span className="text-sm font-medium text-slate-700">Load example:</span>
            {DEMOS.map((d) => (
              <button key={d.label} type="button" onClick={() => loadDemo(d)} title={d.hint}
                className="rounded-full border border-slate-300 px-3 py-1 text-sm text-slate-700 hover:bg-slate-100">
                {d.label}
              </button>
            ))}
          </div>
          <p className="mb-4 text-xs text-slate-500">
            Examples use made-up outlets (DEMO-01 …), so reasons about an outlet's history cannot appear for them.
          </p>

          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Claim ID (optional)"><input className="field-input" value={form.claim_id} onChange={set('claim_id')} /></Field>
            <Field label="Submitted at"><input type="datetime-local" className="field-input" value={form.submitted_at} onChange={set('submitted_at')} /></Field>
            <Field label="Partner ID"><input className="field-input" value={form.partner_id} onChange={set('partner_id')} placeholder="e.g. DEMO-01" /></Field>
            <Field label="Product (SKU)">
              <select className="field-input" value={form.sku} onChange={set('sku')}>
                <option value="">Choose a product…</option>
                {meta?.skus.map((s) => (
                  <option key={s.sku} value={s.sku}>{s.sku} · {s.family} · {rs(s.list_price_inr)}</option>
                ))}
              </select>
            </Field>
            <Field label="Product serial"><input className="field-input" value={form.product_serial} onChange={set('product_serial')} /></Field>
            <Field label="Days since purchase"><input type="number" min="0" className="field-input" value={form.days_since_purchase} onChange={set('days_since_purchase')} /></Field>
            <Field label="Claim amount (Rs)"><input type="number" min="1" className="field-input" value={form.claim_amount_inr} onChange={set('claim_amount_inr')} /></Field>
            <Field label="Customer's earlier claims"><input type="number" min="0" className="field-input" value={form.customer_prior_claims} onChange={set('customer_prior_claims')} /></Field>
            <Field label="Photo attached?">
              <select className="field-input" value={form.photo_attached} onChange={set('photo_attached')}>
                <option value="Y">Yes</option><option value="N">No</option>
              </select>
            </Field>
            <Field label="Inspected by the partner?">
              <select className="field-input" value={form.partner_inspected} onChange={set('partner_inspected')}>
                <option value="Y">Yes</option><option value="N">No</option>
              </select>
            </Field>
            <div className="sm:col-span-2">
              <Field label="Fault description"><input className="field-input" value={form.claim_description} onChange={set('claim_description')} placeholder="e.g. motor not running" /></Field>
            </div>
            <div className="sm:col-span-2">
              <Field label="Inspector note (optional)"><input className="field-input" value={form.inspector_note} onChange={set('inspector_note')} /></Field>
            </div>
          </div>

          <button type="submit" disabled={busy}
            className="mt-5 w-full rounded-md bg-sky-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-sky-800 disabled:opacity-60 sm:w-auto">
            {busy ? 'Scoring…' : 'Score claim'}
          </button>
        </form>

        <section className="lg:col-span-2" aria-live="polite">
          {error && (
            <div className="card border-rose-200 bg-rose-50">
              <h2 className="text-sm font-semibold text-rose-900">We could not score this claim</h2>
              {error.fields.length > 0 ? (
                <>
                  <p className="mt-1 text-sm text-rose-800">Please check these fields:</p>
                  <ul className="mt-2 list-disc pl-5 text-sm text-rose-800">
                    {error.fields.map((f, i) => (
                      <li key={i}>{f.field ? <span className="font-medium">{LABELS[f.field] || f.field}</span> : null}{f.field ? ': ' : ''}{f.message}</li>
                    ))}
                  </ul>
                </>
              ) : (
                <p className="mt-1 text-sm text-rose-800">{error.message}</p>
              )}
            </div>
          )}
          {!error && !result && (
            <div className="card text-sm text-slate-500">
              Fill in a claim or load an example, then press <span className="font-medium text-slate-700">Score claim</span>.
            </div>
          )}
          {result && <Result r={result} />}
        </section>
      </div>
    </div>
  )
}

function Result({ r }) {
  const calc = r.rupee_calculation
  const check = r.decision === 'check'
  return (
    <div className="card space-y-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="text-xs uppercase tracking-wide text-slate-500">Chance of fraud</div>
          <div className="text-4xl font-semibold text-slate-900">{(r.fraud_probability * 100).toFixed(1)}%</div>
          <span className={`mt-2 inline-block rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ${BAND[r.risk_band]}`}>
            {r.risk_band} risk
          </span>
        </div>
        <div className={`rounded-lg px-4 py-3 text-center ${check ? 'bg-rose-600 text-white' : 'bg-emerald-600 text-white'}`}>
          <div className="text-xs uppercase tracking-wide opacity-90">Decision</div>
          <div className="text-xl font-bold">{check ? 'CHECK' : 'PAY'}</div>
        </div>
      </div>

      <div>
        <h3 className="text-sm font-semibold text-slate-800">Is a check worth it?</h3>
        <dl className="mt-2 space-y-1 text-sm">
          <div className="flex justify-between"><dt className="text-slate-600">Expected fraud stopped</dt><dd className="tabular-nums">+ {rs(calc.expected_fraud_stopped_rs)}</dd></div>
          <div className="flex justify-between"><dt className="text-slate-600">Goodwill if it is genuine</dt><dd className="tabular-nums">− {rs(calc.expected_goodwill_cost_rs)}</dd></div>
          <div className="flex justify-between"><dt className="text-slate-600">Cost of the check</dt><dd className="tabular-nums">− {rs(calc.check_cost_rs)}</dd></div>
          <div className="flex justify-between border-t border-slate-200 pt-1 font-semibold">
            <dt>Expected result of checking</dt>
            <dd className={`tabular-nums ${calc.expected_net_rs > 0 ? 'text-rose-700' : 'text-emerald-700'}`}>
              {calc.expected_net_rs >= 0 ? '+ ' : '− '}{rs(Math.abs(calc.expected_net_rs))}
            </dd>
          </div>
        </dl>
        <p className="mt-2 text-xs text-slate-500">{calc.explanation}</p>
        {check && r.risk_band === 'low' && (
          <p className="mt-1 text-xs text-slate-500">The chance is low, but the claim is large enough that a check still pays.</p>
        )}
      </div>

      <div>
        <h3 className="text-sm font-semibold text-slate-800">Why</h3>
        {r.reasons.length === 0 && !r.reason_in_favour && <p className="mt-1 text-sm text-slate-500">No strong signals either way.</p>}
        <ul className="mt-2 space-y-2 text-sm">
          {r.reasons.map((x, i) => (
            <li key={i} className="flex gap-2"><span className="mt-0.5 text-rose-600" aria-hidden>▲</span><span>{x.text}</span></li>
          ))}
          {r.reason_in_favour && (
            <li className="flex gap-2"><span className="mt-0.5 text-emerald-600" aria-hidden>▼</span>
              <span><span className="font-medium">In its favour: </span>{r.reason_in_favour.text}</span></li>
          )}
        </ul>
      </div>

      {r.warnings.length > 0 && (
        <div className="rounded-md border border-amber-300 bg-amber-50 p-3">
          <h3 className="text-sm font-semibold text-amber-900">Please note</h3>
          <ul className="mt-1 list-disc space-y-1 pl-5 text-sm text-amber-900">
            {r.warnings.map((w, i) => <li key={i}>{w}</li>)}
          </ul>
        </div>
      )}

      <p className="text-xs text-slate-500">
        Model {r.model_version} · fraud results known up to {r.fraud_results_known_up_to} · {calc.capacity_note}
      </p>
    </div>
  )
}
