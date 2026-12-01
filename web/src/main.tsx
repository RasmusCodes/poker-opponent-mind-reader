import React from "react";
import { createRoot } from "react-dom/client";
import { App } from "./app";

const el = document.getElementById("root");
if (el) createRoot(el).render(<App />);

// Embedded in rasmuscodes.github.io: report the content height to the host page, which sizes the iframe.
if (window.parent !== window) {
  const post = () => window.parent.postMessage({ type: "mindreader:height", height: document.documentElement.scrollHeight }, "*");
  new ResizeObserver(post).observe(document.body);
  window.addEventListener("load", post);
}
