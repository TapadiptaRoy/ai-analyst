interface Props {
  columns: string[];
  rows: unknown[][];
  rowCount: number;
  truncated: boolean;
}

const ISO_DATE = /^\d{4}-\d{2}-\d{2}(T00:00:00(\.0+)?)?$/;

function formatCell(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") {
    return Number.isInteger(value)
      ? value.toLocaleString()
      : value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }
  if (typeof value === "string" && ISO_DATE.test(value)) return value.slice(0, 10);
  if (typeof value === "string" && value.includes("T")) return value.replace("T", " ").slice(0, 19);
  return String(value);
}

function prettyHeader(name: string): string {
  const s = name.replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export default function DataTable({ columns, rows, rowCount, truncated }: Props) {
  if (columns.length === 0) return null;
  const numeric = columns.map((_, j) => rows.length > 0 && rows.every((r) => r[j] === null || typeof r[j] === "number"));
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {columns.map((c, j) => (
              <th key={c} className={numeric[j] ? "num" : undefined}>
                {prettyHeader(c)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((v, j) => (
                <td key={j} className={typeof v === "number" ? "num" : undefined}>
                  {formatCell(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="table-note">
        {rowCount.toLocaleString()} row{rowCount === 1 ? "" : "s"}
        {truncated ? ` (showing the first ${rows.length})` : ""}
      </p>
    </div>
  );
}
