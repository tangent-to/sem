// Type-checked by tests/docs.test.js against types/, through the package's
// own name, as a TypeScript user would import it.
import { buildModel, cfa, help, parseModel, sampleCov, sem, version } from '@tangent.to/sem';

const syntax = 'visual =~ x1 + x2 + x3';
const rows = parseModel(syntax);
const first = rows[0];
const op: '=~' | '~' | '~~' = first.op;

const model = buildModel(rows, ['x1', 'x2', 'x3']);
const t: number = model.t;
const p: number = model.p;

const data = [
  { x1: 1, x2: 2, x3: 3 },
  { x1: 2, x2: 3, x3: 4 },
  { x1: 3, x2: 4, x3: 5 },
];
const cov = sampleCov(data, ['x1', 'x2', 'x3']);
const n: number = cov.n;
const S: number[][] = cov.S;

const fit = sem(syntax, { cov: S, n, names: ['x1', 'x2', 'x3'] });
const chisq: number = fit.fit.chisq;
const df: number = fit.fit.df;
const loading: number = fit.estimates[0].est;
const summary: string = fit.summary();
const converged: boolean = fit.converged;

const alias = cfa(syntax, { data });
const aliasChisq: number = alias.fit.chisq;

const text: Promise<string> = help('sem');
const s: string = version;
// @ts-expect-error: sem needs a model syntax
sem();
export { op, t, p, n, chisq, df, loading, summary, converged, aliasChisq, text, s };
