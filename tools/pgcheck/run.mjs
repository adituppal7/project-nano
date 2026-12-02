// Run the export query and energy_fleet_status() in PGlite (Postgres in WASM).
//   node run.mjs <schema.sql> <seed.sql> <function.sql> <export.sql>
// Prints {"rows": [...export rows...], "status": {...energy_fleet_status()...}, "today": "YYYY-MM-DD"}
import { PGlite } from '@electric-sql/pglite';
import { readFileSync } from 'node:fs';

const [schema, seed, fn, exportSql] = process.argv.slice(2).map((f) => readFileSync(f, 'utf8'));
// Dates as the Management API returns them: plain 'YYYY-MM-DD' strings.
const parsers = { 1082: (v) => v };

const db = new PGlite();
await db.exec(schema);
await db.exec(seed);
await db.exec(fn);
const rows = (await db.query(exportSql, [], { parsers })).rows;
const st = (await db.query('select energy_fleet_status() as j, current_date::text as today', [], { parsers })).rows[0];
process.stdout.write(JSON.stringify({ rows, status: st.j, today: st.today }));
await db.close();
