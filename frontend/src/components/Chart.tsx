import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

interface Props {
  figure: { data: object[]; layout: object };
}

/** Renders the Plotly figure (JSON) sent by the backend. */
export default function Chart({ figure }: Props) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const base = figure.layout as Record<string, unknown>;
    const layout = {
      ...base,
      autosize: true,
      font: { family: "Inter, system-ui, sans-serif" },
      margin: { l: 80, r: 24, t: 60, b: 60 },
      xaxis: { ...(base.xaxis as object), automargin: true },
      yaxis: { ...(base.yaxis as object), automargin: true },
    };
    Plotly.react(el, figure.data as Plotly.Data[], layout as Partial<Plotly.Layout>, {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d"],
    });
    return () => {
      Plotly.purge(el);
    };
  }, [figure]);

  return <div ref={ref} className="chart" />;
}
