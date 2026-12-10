import React, { useState } from 'react'
import { AlertTriangle, ChevronDown, ChevronUp, Cpu, Database, Layers } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useApp } from '../context/AppContext'
import { tFor } from '../i18n/translations'

export const ModelDatasetPage: React.FC = () => {
  const { lang, modelInfo, datasetInfo } = useApp()
  const t = tFor(lang)
  const [archOpen, setArchOpen] = useState(false)

  const m = modelInfo?.model ?? {}
  const tr = modelInfo?.training ?? {}
  const met = modelInfo?.metrics ?? {}
  const dsSum = datasetInfo?.summary ?? {}
  const cl = dsSum.cleaned_dataset ?? {}
  const orig = dsSum.original_dataset ?? {}
  const splits = datasetInfo?.splits ?? {}
  const clDist = datasetInfo?.class_distribution ?? {}

  const splitChartData = [
    { split: 'Train', Original: orig.splits?.train ?? 0, Cleaned: cl.splits?.train ?? 0 },
    { split: 'Validation', Original: orig.splits?.valid ?? 0, Cleaned: cl.splits?.valid ?? 0 },
    { split: 'Test', Original: orig.splits?.test ?? 0, Cleaned: cl.splits?.test ?? 0 },
  ]

  const cm = met.confusion_matrix

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold tracking-tight sm:text-2xl">{t.modelPage.title}</h2>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">{t.modelPage.subtitle}</p>
      </div>

      {/* Model Audit + Test Evaluation */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="space-y-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Cpu className="h-4 w-4 text-[var(--accent-amber)]" />
            <span>{t.modelPage.modelCard}</span>
          </div>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-xl bg-[var(--bg-secondary)] p-3">
              <div className="text-[var(--text-secondary)]">Stage-1 Detector (YOLO)</div>
              <div className="mt-1 font-semibold">
                {m.detector?.architecture || m.architecture || 'YOLOv8n'}
                {m.detector?.train_run_name || m.train_run_name ? ` (${m.detector?.train_run_name || m.train_run_name})` : ''}
              </div>
              <div dir="ltr" className="mt-1 truncate font-mono-tech text-[10px] text-[var(--text-secondary)]">
                {m.detector?.weights_path || m.weights_path || 'weights/best.pt'}
              </div>
            </div>
            <div className="rounded-xl bg-[var(--bg-secondary)] p-3">
              <div className="text-[var(--text-secondary)]">Stage-2 Classifier (Fertility)</div>
              <div className="mt-1 font-semibold">
                {m.classifier?.architecture || 'EfficientNet-B0'} • {m.classifier?.loaded ? 'Loaded' : 'Unavailable'}
              </div>
              <div dir="ltr" className="mt-1 truncate font-mono-tech text-[10px] text-[var(--text-secondary)]">
                {m.classifier?.weights_path || 'effnet_best.pt'}
              </div>
            </div>
            <div className="rounded-xl bg-[var(--bg-secondary)] p-3">
              <div className="text-[var(--text-secondary)]">Stage-1 / Stage-2 Inputs</div>
              <div className="mt-1 font-semibold tabular-nums">
                {m.input_image_size || 640}×640 det → 224×224 RGB clf
              </div>
            </div>
            <div className="rounded-xl bg-[var(--bg-secondary)] p-3">
              <div className="text-[var(--text-secondary)]">Classifier Classes</div>
              <div dir="ltr" className="mt-1 font-mono-tech text-[11px] font-semibold text-[var(--accent-teal)]">
                0=Fertile, 1=Infertile
              </div>
            </div>
          </div>

          {(m.detector?.weights_sha256 || m.weights_sha256) && (
            <div className="rounded-xl bg-[var(--bg-secondary)] p-3 text-xs space-y-1.5">
              <div>
                <div className="text-[var(--text-secondary)]">Detector SHA-256</div>
                <div dir="ltr" className="mt-0.5 break-all font-mono-tech text-[11px] text-[var(--accent-teal)]">
                  {m.detector?.weights_sha256 || m.weights_sha256}
                </div>
              </div>
              {m.classifier?.weights_sha256 && (
                <div>
                  <div className="text-[var(--text-secondary)]">Classifier SHA-256</div>
                  <div dir="ltr" className="mt-0.5 break-all font-mono-tech text-[11px] text-[var(--accent-amber)]">
                    {m.classifier.weights_sha256}
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="rounded-xl border border-[var(--semantic-warning)]/40 bg-[var(--semantic-warning)]/10 p-3 text-xs">
            <div className="flex items-center gap-1.5 font-semibold text-[var(--semantic-warning)]">
              <AlertTriangle className="h-3.5 w-3.5" />
              <span>{t.common.mappingWarningTitle}</span>
            </div>
            <p className="mt-1 text-[var(--text-secondary)]">{m.class_mapping_note || t.common.mappingWarningBody}</p>
          </div>
        </div>

        {/* Model Evaluation */}
        <div className="space-y-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
          <div className="text-sm font-semibold">{t.modelPage.evalCard}</div>

          {!met.independent_metrics_available ? (
            <div className="rounded-xl border border-dashed border-[var(--border-subtle)] p-6 text-xs text-[var(--text-secondary)]">
              {met.policy || 'Evaluation metrics unavailable.'}
            </div>
          ) : (
            <>
              <div className="grid grid-cols-3 gap-3 text-xs">
                {[
                  { label: 'Precision', val: met.precision },
                  { label: 'Recall', val: met.recall },
                  { label: 'F1 Score', val: met.f1 },
                  { label: 'mAP50', val: met.mAP50 },
                  { label: 'mAP50-95', val: met.mAP50_95 },
                  { label: 'Raw ID Acc', val: met.top1_raw_id_accuracy },
                ].map((item) => (
                  <div key={item.label} className="rounded-xl bg-[var(--bg-secondary)] p-3">
                    <div className="text-[var(--text-secondary)]">{item.label}</div>
                    <div className="mt-1 text-base font-bold tabular-nums text-[var(--accent-teal)]">
                      {item.val != null ? Number(item.val).toFixed(4) : '—'}
                    </div>
                  </div>
                ))}
              </div>

              {cm && (
                <div className="rounded-xl bg-[var(--bg-secondary)] p-3 text-xs">
                  <div className="mb-2 font-semibold">Raw Class-ID Confusion Matrix (189 test images)</div>
                  <table className="w-full text-center font-mono-tech">
                    <thead>
                      <tr className="text-[var(--text-secondary)]">
                        <th className="py-1 text-start">GT \ Pred</th>
                        <th>Pred 0</th>
                        <th>Pred 1</th>
                        <th>Missed</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr className="border-t border-[var(--border-subtle)]">
                        <td className="py-1.5 text-start font-semibold">GT 0</td>
                        <td>{cm['0']?.['0']}</td>
                        <td>{cm['0']?.['1']}</td>
                        <td>{cm['0']?.missed}</td>
                      </tr>
                      <tr className="border-t border-[var(--border-subtle)]">
                        <td className="py-1.5 text-start font-semibold">GT 1</td>
                        <td>{cm['1']?.['0']}</td>
                        <td>{cm['1']?.['1']}</td>
                        <td>{cm['1']?.missed}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}

              {met.historical_previous_model && (
                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-3 text-[11px] text-[var(--text-secondary)]">
                  <div className="font-semibold text-[var(--text-primary)]">
                    Historical Previous Model Reference ({met.historical_previous_model.train_run_name || 'v3'} •{' '}
                    <span className="font-mono-tech">
                      {String(met.historical_previous_model.checkpoint_sha256 || '').slice(0, 12)}…
                    </span>
                    )
                  </div>
                  <div className="mt-1 tabular-nums">
                    mAP50: {Number(met.historical_previous_model.mAP50 ?? 0).toFixed(4)} →{' '}
                    <strong className="text-[var(--accent-teal)]">{Number(met.mAP50 ?? 0).toFixed(4)}</strong> | mAP50-95:{' '}
                    {Number(met.historical_previous_model.mAP50_95 ?? 0).toFixed(4)} →{' '}
                    <strong className="text-[var(--accent-teal)]">{Number(met.mAP50_95 ?? 0).toFixed(4)}</strong> | Raw ID Acc:{' '}
                    {(Number(met.historical_previous_model.top1_raw_id_accuracy ?? 0) * 100).toFixed(2)}% →{' '}
                    <strong className="text-[var(--accent-teal)]">{(Number(met.top1_raw_id_accuracy ?? 0) * 100).toFixed(2)}%</strong>
                  </div>
                </div>
              )}

              <p className="text-[11px] leading-relaxed text-[var(--semantic-warning)]">{met.policy}</p>
            </>
          )}
        </div>
      </div>

      {/* Dataset Overview */}
      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
        <div className="mb-4 flex items-center gap-2 text-sm font-semibold">
          <Database className="h-4 w-4 text-[var(--accent-teal)]" />
          <span>{t.modelPage.datasetCard}</span>
        </div>

        <div className="grid gap-6 lg:grid-cols-2">
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-xl bg-[var(--bg-secondary)] p-3.5">
                <div className="text-[var(--text-secondary)]">Cleaned Archive (Verified)</div>
                <div className="mt-1 text-2xl font-bold tabular-nums text-[var(--accent-teal)]">
                  {(cl.total_images ?? 3527).toLocaleString()}
                </div>
                <div className="mt-1 text-[11px] text-[var(--text-secondary)]">
                  1,255 perceptual-hash groups • 0 train/test stem overlap
                </div>
              </div>
              <div className="rounded-xl bg-[var(--bg-secondary)] p-3.5">
                <div className="text-[var(--text-secondary)]">Original Documented</div>
                <div className="mt-1 text-2xl font-bold tabular-nums text-[var(--accent-amber)]">
                  {(orig.total_images ?? 4396).toLocaleString()}
                </div>
                <div className="mt-1 text-[11px] text-[var(--text-secondary)]">
                  Roboflow CC BY 4.0 • Split leakage documented
                </div>
              </div>
            </div>

            <div className="rounded-xl bg-[var(--bg-secondary)] p-3.5 text-xs">
              <div className="mb-1.5 font-semibold">Raw Class IDs in Cleaned Archive</div>
              <div className="flex flex-wrap gap-4 tabular-nums">
                <span>Raw Class 0: <strong>{clDist.raw_class_instances?.['0']?.toLocaleString() ?? '1,828'}</strong></span>
                <span>Raw Class 1: <strong>{clDist.raw_class_instances?.['1']?.toLocaleString() ?? '1,699'}</strong></span>
                <span>Total Boxes: <strong>{(cl.total_annotations ?? 3527).toLocaleString()}</strong></span>
              </div>
              <div className="mt-2 text-[11px] text-[var(--text-secondary)]">{clDist.class_mapping_note}</div>
            </div>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={splitChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="split" stroke="var(--text-secondary)" fontSize={12} />
                <YAxis stroke="var(--text-secondary)" fontSize={12} />
                <Tooltip />
                <Legend />
                <Bar dataKey="Original" fill="#FFB65C" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Cleaned" fill="#2DD4BF" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Expandable RAG Architecture */}
      <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5">
        <button
          type="button"
          onClick={() => setArchOpen((o) => !o)}
          className="flex w-full items-center justify-between text-start text-sm font-semibold"
        >
          <span className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-[var(--semantic-info)]" />
            {t.modelPage.ragCard} ({modelInfo?.rag?.chunks?.toLocaleString() ?? 1868} chunks • {modelInfo?.rag?.retrieval_mode ?? 'hybrid'})
          </span>
          {archOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
        </button>
        {archOpen && (
          <div className="mt-4 grid gap-3 text-xs text-[var(--text-secondary)] sm:grid-cols-3">
            <div className="rounded-xl bg-[var(--bg-secondary)] p-3">
              <div className="font-semibold text-[var(--text-primary)]">Dense + Lexical Hybrid Search</div>
              <p className="mt-1">
                CPU `intfloat/multilingual-e5-small` normalized vectors fused with Arabic-normalized BM25 via Reciprocal Rank Fusion.
              </p>
            </div>
            <div className="rounded-xl bg-[var(--bg-secondary)] p-3">
              <div className="font-semibold text-[var(--text-primary)]">Deterministic Data Tools</div>
              <p className="mt-1">
                Exact dataset splits, cleaning statistics, checkpoint metadata, and scan comparisons are queried from verified Python tools.
              </p>
            </div>
            <div className="rounded-xl bg-[var(--bg-secondary)] p-3">
              <div className="font-semibold text-[var(--text-primary)]">Gemini + Grounding Guardrails</div>
              <p className="mt-1">
                Single-call Gemini generation with citation validation, source deduplication, mock disclosure, and bilingual offline fallbacks.
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
