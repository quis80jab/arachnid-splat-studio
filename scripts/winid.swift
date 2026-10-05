import CoreGraphics
let list = CGWindowListCopyWindowInfo([.optionAll], kCGNullWindowID) as! [[String: Any]]
for w in list where (w[kCGWindowOwnerName as String] as? String) == "ARACHNID Splat Studio" && (w[kCGWindowLayer as String] as? Int) == 0 {
  print(w[kCGWindowNumber as String]!, w[kCGWindowIsOnscreen as String] ?? "-", w[kCGWindowBounds as String]!)
}
