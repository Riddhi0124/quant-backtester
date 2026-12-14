import { FormEvent, useEffect, useState } from "react";
import { Area, AreaChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

type Metrics = Record<string, number | null>;
type Point = { date: string; equity: number; benchmark: number; drawdown: number };
type Fold = { test_start: string; test_end: string; params: Record<string, number>; in_sample_sharpe: number; out_of_sample_sharpe: number };
type Response = {
  run_id: number; metrics: Metrics; benchmark: Metrics; curve: Point[];
  folds?: Fold[]; mean_in_sample_sharpe?: number; candidates_tried?: number;
};
type Symbol = { symbol: string; start: string; end: string; bars: number; source: string };

const pct = (v: number | null) => (v == null ? "n/a" : `${(v * 100).toFixed(1)}%`);
const num = (v: number | null) => (v == null ? "n/a" : v.toFixed(2));

const TILES: [string, string, (v: number | null) => string][] = [
  ["Sharpe", "sharpe", num], ["CAGR", "cagr", pct], ["Max drawdown", "max_drawdown", pct],
  ["Volatility", "volatility", pct], ["Sortino", "sortino", num], ["Annual turnover", "annual_turnover", num],
];

const axis = { stroke: "var(--muted)", fontSize: 12, tickLine: false };
const tooltip = { background: "var(--bg)", border: "1px solid var(--line)", color: "var(--ink)" };

export default function App() {
  const [symbols, setSymbols] = useState<Symbol[]>([]);
  const [form, setForm] = useState({
    symbol: "", strategy: "sma_crossover", mode: "walkforward",
    commission_bps: 1, slippage_bps: 5, allow_short: false,
  });
  const [data, setData] = useState<Response | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    fetch("/api/symbols")
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((list: Symbol[]) => {
        setSymbols(list);
        setForm((f) => ({ ...f, symbol: list[0]?.symbol ?? "" }));
      })
      .catch(() => setError("Cannot reach the API. Is uvicorn running on port 8000?"));
  }, []);

  async function run(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    const { mode, ...body } = form;
    try {
      const res = await fetch(`/api/${mode}`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(typeof json.detail === "string" ? json.detail : "Invalid request");
      setData(json);
    } catch (e) {
      setData(null);
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const set = (key: keyof typeof form, value: string | number | boolean) => setForm({ ...form, [key]: value });
  const source = symbols.find((s) => s.symbol === form.symbol);

  return (
    <main>
      <h1>Quant Backtester</h1>
      <form onSubmit={run}>
        <label>Symbol
          <select value={form.symbol} onChange={(e) => set("symbol", e.target.value)}>
            {symbols.map((s) => <option key={s.symbol}>{s.symbol}</option>)}
          </select>
        </label>
        <label>Strategy
          <select value={form.strategy} onChange={(e) => set("strategy", e.target.value)}>
            <option value="sma_crossover">SMA crossover</option>
            <option value="momentum">Momentum</option>
            <option value="mean_reversion">Mean reversion</option>
          </select>
        </label>
        <label>Test
          <select value={form.mode} onChange={(e) => set("mode", e.target.value)}>
            <option value="walkforward">Walk-forward (out of sample)</option>
            <option value="backtest">Single backtest (default params)</option>
          </select>
        </label>
        <label>Commission (bps)
          <input type="number" min={0} step={0.5} value={form.commission_bps} onChange={(e) => set("commission_bps", +e.target.value)} />
        </label>
        <label>Slippage (bps)
          <input type="number" min={0} step={0.5} value={form.slippage_bps} onChange={(e) => set("slippage_bps", +e.target.value)} />
        </label>
        <label className="check">
          <input type="checkbox" checked={form.allow_short} onChange={(e) => set("allow_short", e.target.checked)} /> Allow short
        </label>
        <button disabled={busy || !form.symbol}>{busy ? "Running…" : "Run"}</button>
      </form>
      {source?.source === "synthetic" && <p className="note">Synthetic data: results say nothing about real markets.</p>}
      {error && <p className="error" role="alert">{error}</p>}
      {data && (
        <>
          <div className="tiles">
            {TILES.map(([name, key, format]) => (
              <div className="tile" key={key}>
                <span>{name}</span><b>{format(data.metrics[key])}</b>
                {key !== "annual_turnover" && <small>Buy &amp; hold {format(data.benchmark[key])}</small>}
              </div>
            ))}
          </div>
          <p className="note">
            Sharpe 95% block-bootstrap interval: {num(data.metrics.sharpe_ci_low)} to {num(data.metrics.sharpe_ci_high)}.
            {data.folds && ` Mean in-sample Sharpe ${num(data.mean_in_sample_sharpe!)} across ${data.folds.length} folds, ${data.candidates_tried} parameter sets tried.`}
          </p>
          <h2>Growth of $1</h2>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={data.curve} syncId="t">
              <CartesianGrid stroke="var(--line)" vertical={false} />
              <XAxis dataKey="date" minTickGap={60} {...axis} />
              <YAxis domain={["auto", "auto"]} width={50} tickFormatter={(v: number) => v.toFixed(1)} {...axis} />
              <Tooltip contentStyle={tooltip} formatter={(v: unknown) => Number(v).toFixed(3)} />
              <Legend />
              <Line dataKey="equity" name="Strategy" stroke="var(--s1)" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line dataKey="benchmark" name="Buy & hold" stroke="var(--s2)" strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
          <h2>Strategy drawdown</h2>
          <ResponsiveContainer width="100%" height={180}>
            <AreaChart data={data.curve} syncId="t">
              <CartesianGrid stroke="var(--line)" vertical={false} />
              <XAxis dataKey="date" minTickGap={60} {...axis} />
              <YAxis width={50} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} {...axis} />
              <Tooltip contentStyle={tooltip} formatter={(v: unknown) => pct(Number(v))} />
              <Area baseValue={0} dataKey="drawdown" name="Drawdown" stroke="var(--s1)" fill="var(--s1)" fillOpacity={0.2} isAnimationActive={false} />
            </AreaChart>
          </ResponsiveContainer>
          {data.folds && (
            <>
              <h2>Walk-forward folds</h2>
              <div className="scroll">
                <table>
                  <thead><tr><th>Test window</th><th>Chosen parameters</th><th>In-sample Sharpe</th><th>Out-of-sample Sharpe</th></tr></thead>
                  <tbody>
                    {data.folds.map((f) => (
                      <tr key={f.test_start}>
                        <td>{f.test_start} to {f.test_end}</td>
                        <td>{Object.entries(f.params).map(([k, v]) => `${k}=${v}`).join(", ")}</td>
                        <td>{num(f.in_sample_sharpe)}</td><td>{num(f.out_of_sample_sharpe)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </>
      )}
    </main>
  );
}
