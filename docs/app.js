// ---------------------------------------------------------------------
// Fitted piecewise-linear model parameters: the updated parameters,
// ampsim.score.PARAMS (docs_src/DemoMaker.ipynb checks they match)
// ---------------------------------------------------------------------
const MODEL = {
  m: -70.89025506539801,
  d0: 0.4536873755234269
};

function predictedMushraFromLogMfcc(x) {
  const y = x <= MODEL.d0 ? 100 : 100 + MODEL.m * (x - MODEL.d0);
  return Math.max(0, Math.min(100, y));
}

function fmt(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }

  return Number(value).toFixed(digits);
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function escapeAttr(value) {
  return escapeHtml(value);
}

// ---------------------------------------------------------------------
// Plot state
// ---------------------------------------------------------------------
let plotInitialized = false;

// Trace order:
//   0 = fitted line
//   1 = demo examples
//   2 = selected example highlight
const SELECTED_TRACE_INDEX = 2;

// ---------------------------------------------------------------------
// DOM elements
// ---------------------------------------------------------------------
const titleEl = document.getElementById("example-title");
const metadataEl = document.getElementById("metadata");
const trackswitchContainer = document.getElementById("trackswitch-player");


// ---------------------------------------------------------------------
// TrackSwitch player
// ---------------------------------------------------------------------
function waitForAudioMetadata(audioEl) {
  return new Promise(resolve => {
    if (
      audioEl.readyState >= 1 &&
      Number.isFinite(audioEl.duration) &&
      audioEl.duration > 0
    ) {
      resolve();
      return;
    }

    const cleanup = () => {
      audioEl.removeEventListener("loadedmetadata", onLoadedMetadata);
      audioEl.removeEventListener("canplay", onLoadedMetadata);
      audioEl.removeEventListener("error", onError);
    };

    const onLoadedMetadata = () => {
      cleanup();
      resolve();
    };

    const onError = () => {
      cleanup();
      console.warn("Audio failed to load:", audioEl.currentSrc || audioEl.src, audioEl.error);
      resolve();
    };

    audioEl.addEventListener("loadedmetadata", onLoadedMetadata, { once: true });
    audioEl.addEventListener("canplay", onLoadedMetadata, { once: true });
    audioEl.addEventListener("error", onError, { once: true });

    audioEl.load();

    setTimeout(() => {
      cleanup();
      resolve();
    }, 3000);
  });
}

async function initialiseTrackSwitch(widgetEl, fallbackHtml) {
  if (!window.jQuery) {
    throw new Error("jQuery has not loaded. TrackSwitch requires jQuery.");
  }

  const $ = window.jQuery;
  const $widget = $(widgetEl);

  if (typeof $widget.trackSwitch !== "function") {
    const availablePlugins = Object.keys($.fn)
      .filter(k => k.toLowerCase().includes("track"))
      .join(", ");

    throw new Error(
      "TrackSwitch plugin was not found as $.fn.trackSwitch. " +
      `Available track-related plugins: ${availablePlugins || "none"}`
    );
  }

  try {
    const audioEls = Array.from(widgetEl.querySelectorAll("audio"));

    await Promise.all(audioEls.map(waitForAudioMetadata));

    console.log(
      "Audio metadata before TrackSwitch:",
      audioEls.map(audio => ({
        title: audio.getAttribute("title"),
        src: audio.currentSrc || audio.src,
        duration: audio.duration,
        readyState: audio.readyState,
        error: audio.error
      }))
    );

    $widget.trackSwitch();

    console.log("TrackSwitch initialised.");

    setTimeout(() => {
      console.log("TrackSwitch widget classes:", widgetEl.className);
    }, 500);
  } catch (error) {
    console.warn("TrackSwitch initialisation failed:", error);
    trackswitchContainer.innerHTML = fallbackHtml;
  }
}

function mountTrackSwitch(example) {
  const refUrl = escapeAttr(example.reference_audio);
  const emuUrl = escapeAttr(example.emulation_audio);

  const fallbackHtml = `
    <p class="error">
      TrackSwitch could not be initialised. Showing separate fallback players.
    </p>

    <h4>Reference</h4>
    <audio controls preload="none" src="${refUrl}"></audio>

    <h4>Emulation</h4>
    <audio controls preload="none" src="${emuUrl}"></audio>
  `;

  /*
    TrackSwitch documented structure:
    one .trackSwitch container with one <audio> element per track.

    Important: each <audio> contains a <source> element.
    Some TrackSwitch versions inspect child <source> elements rather than
    the src attribute on the <audio> itself.
  */
  trackswitchContainer.innerHTML = `
    <div
      id="trackswitch-widget"
      class="trackSwitch"
    >
      <audio
        title="Reference"
        data-name="Reference"
        data-label="Reference"
        preload="auto"
      >
        <source
          src="${refUrl}"
          type="audio/wav"
        >
      </audio>

      <audio
        title="Emulation"
        data-name="Emulation"
        data-label="Emulation"
        preload="auto"
      >
        <source
          src="${emuUrl}"
          type="audio/wav"
        >
      </audio>
    </div>
  `;

  const widgetEl = document.getElementById("trackswitch-widget");

  requestAnimationFrame(() => {
    initialiseTrackSwitch(widgetEl, fallbackHtml);
  });
}



// ---------------------------------------------------------------------
// Example selection and plot highlighting
// ---------------------------------------------------------------------
function highlightExample(example) {
  if (!plotInitialized) {
    return;
  }

  Plotly.restyle(
    "plot",
    {
      x: [[example.log_mfcc_l1]],
      y: [[example.predicted_mushra]],
      text: [[example.label ?? example.id]],
      customdata: [[example.index]]
    },
    [SELECTED_TRACE_INDEX]
  );
}

function selectExample(example) {
  titleEl.textContent = example.label ?? example.id;

  mountTrackSwitch(example);

  metadataEl.innerHTML = `
    <dl>
      <dt>Example</dt>
      <dd>${escapeHtml(example.id)}</dd>

      <dt>Model</dt>
      <dd>${escapeHtml(example.Model ?? "—")}</dd>

      <dt>Folder</dt>
      <dd>${escapeHtml(example["Folder Name"] ?? "—")}</dd>

      <dt>Clip ID</dt>
      <dd>${escapeHtml(example.clip_id ?? "—")}</dd>

      <dt>MFCC L1</dt>
      <dd>${fmt(example.mfcc_l1, 4)}</dd>

      <dt>log<sub>10</sub> MFCC L1</dt>
      <dd>${fmt(example.log_mfcc_l1, 3)}</dd>

      <dt>Predicted MUSHRA</dt>
      <dd>${fmt(example.predicted_mushra, 1)}</dd>
    </dl>
  `;

  highlightExample(example);
}

// ---------------------------------------------------------------------
// Load examples and draw plot
// ---------------------------------------------------------------------
async function main() {
  const examples = await fetch(`./data/examples.json?v=${Date.now()}`).then(response => {
    if (!response.ok) {
      throw new Error(`Could not load examples.json: ${response.status}`);
    }

    return response.json();
  });

  const processed = examples.map((d, i) => {
    const logMfcc =
      d.log_mfcc_l1 !== undefined && d.log_mfcc_l1 !== null
        ? Number(d.log_mfcc_l1)
        : Math.log10(Number(d.mfcc_l1));

    const predicted =
      d.predicted_mushra !== undefined && d.predicted_mushra !== null
        ? Number(d.predicted_mushra)
        : predictedMushraFromLogMfcc(logMfcc);

    return {
      ...d,
      index: i,
      log_mfcc_l1: logMfcc,
      predicted_mushra: predicted
    };
  });

  if (processed.length === 0) {
    throw new Error("examples.json contains no examples.");
  }

  const xs = processed.map(d => d.log_mfcc_l1);
  const minX = Math.min(...xs, MODEL.d0) - 0.1;
  const maxX = Math.max(...xs, MODEL.d0) + 0.1;

  const fitX = [];
  const fitY = [];

  for (let i = 0; i <= 300; i++) {
    const x = minX + (i / 300) * (maxX - minX);
    fitX.push(x);
    fitY.push(predictedMushraFromLogMfcc(x));
  }

  const fitTrace = {
    x: fitX,
    y: fitY,
    type: "scatter",
    mode: "lines",
    name: "Piecewise-linear fit",
    line: {
      color: "#222222",
      width: 3
    },
    hovertemplate:
      "log10 MFCC L1: %{x:.3f}<br>" +
      "Predicted MUSHRA: %{y:.1f}<extra></extra>"
  };

  const pointTrace = {
    x: processed.map(d => d.log_mfcc_l1),
    y: processed.map(d => d.predicted_mushra),
    type: "scatter",
    mode: "markers",
    name: "Demo examples",
    customdata: processed.map(d => d.index),
    text: processed.map(d => d.label ?? d.id),
    marker: {
      size: 13,
      color: processed.map(d => d.predicted_mushra),
      cmin: 0,
      cmax: 100,
      colorscale: "Viridis",
      line: {
        color: "white",
        width: 1.5
      },
      colorbar: {
        title: "Predicted<br>MUSHRA"
      }
    },
    hovertemplate:
      "<b>%{text}</b><br>" +
      "log10 MFCC L1: %{x:.3f}<br>" +
      "Predicted MUSHRA: %{y:.1f}<br>" +
      "Click to listen<extra></extra>"
  };

  const selectedTrace = {
    x: [],
    y: [],
    type: "scatter",
    mode: "markers",
    name: "Selected example",
    customdata: [],
    text: [],
    marker: {
      size: 22,
      symbol: "circle-open",
      color: "#d62728",
      line: {
        color: "#d62728",
        width: 4
      }
    },
    hovertemplate:
      "<b>Selected: %{text}</b><br>" +
      "log10 MFCC L1: %{x:.3f}<br>" +
      "Predicted MUSHRA: %{y:.1f}<extra></extra>",
    showlegend: true
  };

  const layout = {
    template: "plotly_white",
    margin: {
      l: 70,
      r: 30,
      t: 30,
      b: 70
    },
    xaxis: {
      title: "log10 MFCC L1 distance",
      zeroline: false
    },
    yaxis: {
      title: "Predicted MUSHRA-style similarity score",
      range: [-2, 103],
      dtick: 10
    },
    legend: {
      orientation: "h",
      y: -0.2
    },
    shapes: [
      {
        type: "line",
        x0: MODEL.d0,
        x1: MODEL.d0,
        y0: 0,
        y1: 100,
        line: {
          color: "#999999",
          width: 1.5,
          dash: "dot"
        }
      },
      {
        type: "rect",
        xref: "paper",
        x0: 0,
        x1: 1,
        y0: 90,
        y1: 100,
        fillcolor: "rgba(68, 170, 153, 0.08)",
        line: {
          width: 0
        },
        layer: "below"
      }
    ],
    annotations: [
      {
        x: MODEL.d0,
        y: 5,
        text: "breakpoint",
        showarrow: false,
        xanchor: "left",
        yanchor: "bottom",
        font: {
          size: 12,
          color: "#666666"
        }
      }
    ]
  };

  const config = {
    responsive: true,
    displaylogo: false
  };

  await Plotly.newPlot(
    "plot",
    [fitTrace, pointTrace, selectedTrace],
    layout,
    config
  );

  plotInitialized = true;

  const plotEl = document.getElementById("plot");

  plotEl.on("plotly_click", event => {
    const point = event.points[0];

    if (point.customdata !== undefined && point.customdata !== null) {
      selectExample(processed[point.customdata]);
      return;
    }

    // If the fitted line is clicked instead of a marker, select nearest example.
    const clickedX = point.x;

    const nearest = processed.reduce((best, current) => {
      const bestDist = Math.abs(best.log_mfcc_l1 - clickedX);
      const currentDist = Math.abs(current.log_mfcc_l1 - clickedX);
      return currentDist < bestDist ? current : best;
    }, processed[0]);

    selectExample(nearest);
  });

  // Load and highlight the first example by default.
  selectExample(processed[0]);
}

main().catch(error => {
  console.error(error);

  document.getElementById("plot").innerHTML = `
    <p class="error">
      Could not load the demo. Check that <code>data/examples.json</code> exists,
      that jQuery and TrackSwitch are loaded, and that all audio paths are correct.
    </p>
  `;
});

