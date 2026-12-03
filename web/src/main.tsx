import React from "react";
import { createRoot } from "react-dom/client";
import { App } from "./app";

const el = document.getElementById("root");
if (el) createRoot(el).render(<App />);

// Embedded in rasmuscodes.github.io: report the content height to the host page, which sizes the iframe.
// Measure the app's root element: document.documentElement.scrollHeight never drops below the iframe's own height,
// so it can only grow (a first version grew the frame to 9,553 px for 2,057 px of content).
if (window.parent !== window) {
  const target = document.getElementById("root") ?? document.body;
  let last = 0;
  const post = () => {
    const h = Math.ceil(target.getBoundingClientRect().height) + 16;
    if (Math.abs(h - last) < 2) return;
    last = h;
    window.parent.postMessage({ type: "mindreader:height", height: h }, "*");
  };
  new ResizeObserver(post).observe(target);
  window.addEventListener("load", post);
}
