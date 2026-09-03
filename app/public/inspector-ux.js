/**
 * Two small UI decisions, kept pure so they can be tested without a browser.
 *
 * Both fix things the app got wrong: the capture drawer opened over the graph
 * on every load, and the left rail's stage list looked clickable but was not
 * reliably so — selecting re-rendered the rail, destroying the button that was
 * mid-click, so the intent has to be resolved by delegation from the event
 * target instead.
 */

/**
 * Should the FEEDS drawer be open on load?
 * A remembered choice always wins. With no memory, a site that already has
 * imported inputs starts closed: the drawer exists to find captures, and that
 * site has found them.
 */
export function feedsOpenDefault(stored, inputCount) {
  if (stored === "1" || stored === true || stored === "true") return true;
  if (stored === "0" || stored === false || stored === "false") return false;
  return !(Number(inputCount) > 0);
}

/**
 * The node id a rail click means, resolved from the event target upward.
 * Returns null for clicks that land on the rail's own chrome.
 */
export function railNodeIdFrom(target) {
  const item = target?.closest?.("[data-node-id]");
  const id = item?.dataset?.nodeId;
  return typeof id === "string" && id ? id : null;
}
