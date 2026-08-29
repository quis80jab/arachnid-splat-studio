/** Typed inspector frame sources for a selected pipeline node. */

export function incomingNodeIds(edges = [], nodeId) {
  return [...new Set((edges || []).filter((edge) => edge[1] === nodeId).map((edge) => edge[0]))];
}

export function boundInputs(graph, nodeId) {
  return (graph?.inputs || []).filter((input) => input.boundNode === nodeId);
}

export function captureInputs(graph) {
  return (graph?.inputs || []).filter((input) => /\.(mcap|bag)$/i.test(input.relativePath) || /(^|[._-])thermal\.bin$/i.test(input.relativePath));
}

export function inspectorKind(nodeId) {
  if (nodeId === "segment") return "model";
  if (nodeId === "mcap-merge") return "capture";
  if (nodeId === "video-ingest") return "video";
  if (nodeId === "depth") return "depth";
  if (nodeId === "thermal") return "thermal";
  if (nodeId === "mesh" || nodeId === "viewer" || nodeId === "train") return "artifact";
  if (nodeId === "poses" || nodeId === "georef") return "cloud";
  return "files";
}

export function modelSourceNodeId(graph, modelId = "segment") {
  const incoming = incomingNodeIds(graph?.edges, modelId);
  return incoming.find((id) => id !== "mesh") || incoming[0] || null;
}

export function imageArtifacts(paths = []) {
  return paths.filter((path) => /\.(png|jpe?g|webp)$/i.test(path));
}

export function plyArtifacts(paths = []) {
  return paths.filter((path) => /\.ply$/i.test(path));
}

export function inspectorFrameSet(graph, nodeId, bindings = { pre: [], post: [] }) {
  const kind = inspectorKind(nodeId);
  const modelSource = kind === "model" ? modelSourceNodeId(graph) : null;
  const inputs = boundInputs(graph, nodeId);
  const sourceInputs = modelSource ? boundInputs(graph, modelSource) : [];
  const captures = captureInputs(graph);
  const pool = inputs.length ? inputs : sourceInputs.length ? sourceInputs : captures;
  const mcap = pool.find((input) => /\.mcap$/i.test(input.relativePath));
  const bag = pool.find((input) => /\.bag$/i.test(input.relativePath));
  const thermal = pool.find((input) => /(^|[._-])thermal\.bin$/i.test(input.relativePath));
  const source = mcap || bag || thermal || null;
  return {
    kind,
    scrub: ["capture", "model", "depth", "thermal", "video"].includes(kind),
    sourcePath: source?.relativePath || null,
    deferred: source ? (/\.bag$/i.test(source.relativePath) ? "bag" : /thermal\.bin$/i.test(source.relativePath) ? "thermal" : null) : null,
    preImages: imageArtifacts(bindings.pre),
    postImages: imageArtifacts(bindings.post),
    prePly: plyArtifacts(bindings.pre)[0] || null,
    postPly: plyArtifacts(bindings.post)[0] || null,
    modelSource,
  };
}
