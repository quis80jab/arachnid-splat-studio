// ARACHNID Splat Studio — compact native shell around the Studio web build.
// One WKWebView (system WebKit: WebGPU, Service Workers via WKAppBoundDomains),
// HTTP Basic auth answered from the macOS Keychain, downloads to ~/Downloads.
import AppKit
import Security
import WebKit

let kBundleID = "com.arachnid.splatstudio"
let kAppName = "ARACHNID Splat Studio"
let kDefaultURL = "https://arachnid-splat-studio.vercel.app"
let kDefaultUser = "admin"

// MARK: - Debug log (opt-in: --debug, ARACHNID_DEBUG=1, or `defaults write com.arachnid.splatstudio DebugLog -bool YES`)

enum Log {
    static let enabled: Bool = CommandLine.arguments.contains("--debug")
        || ProcessInfo.processInfo.environment["ARACHNID_DEBUG"] == "1"
        || UserDefaults.standard.bool(forKey: "DebugLog")
    static let dir: URL = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Logs/\(kAppName)", isDirectory: true)
    static let file = dir.appendingPathComponent("studio.log")
    private static let queue = DispatchQueue(label: "log")
    private static let fmt: ISO8601DateFormatter = { let f = ISO8601DateFormatter(); f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]; return f }()

    static func start() {
        guard enabled else { return }
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: dir.appendingPathComponent("eval"), withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: file.path) { FileManager.default.createFile(atPath: file.path, contents: nil) }
        write("---- launch pid=\(ProcessInfo.processInfo.processIdentifier) macOS=\(ProcessInfo.processInfo.operatingSystemVersionString)")
    }

    static func write(_ message: String) {
        guard enabled else { return }
        let line = "\(fmt.string(from: Date())) \(message)\n"
        queue.async {
            guard let h = try? FileHandle(forWritingTo: file) else { return }
            h.seekToEndOfFile(); h.write(line.data(using: .utf8)!); try? h.close()
        }
    }
}

// MARK: - Settings + Keychain

struct Settings {
    static var url: String {
        get { UserDefaults.standard.string(forKey: "StudioURL") ?? kDefaultURL }
        set { UserDefaults.standard.set(newValue, forKey: "StudioURL") }
    }
    static var user: String {
        get { UserDefaults.standard.string(forKey: "StudioUser") ?? kDefaultUser }
        set { UserDefaults.standard.set(newValue, forKey: "StudioUser") }
    }
    static var host: String { URL(string: url)?.host?.lowercased() ?? "" }
    /// Hosts listed in Info.plist WKAppBoundDomains (service workers only run there).
    static var appBoundDomains: [String] {
        (Bundle.main.object(forInfoDictionaryKey: "WKAppBoundDomains") as? [String] ?? []).map { $0.lowercased() }
    }
    static var isAppBound: Bool { appBoundDomains.contains(host) }
}

enum Keychain {
    static let service = kBundleID
    private static func account(_ user: String, _ host: String) -> String { "\(user)@\(host)" }

    static func password(user: String, host: String) -> String? {
        let q: [String: Any] = [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
                                kSecAttrAccount as String: account(user, host), kSecReturnData as String: true,
                                kSecMatchLimit as String: kSecMatchLimitOne]
        var out: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let data = out as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    @discardableResult
    static func save(user: String, host: String, password: String) -> OSStatus {
        let base: [String: Any] = [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
                                   kSecAttrAccount as String: account(user, host)]
        let data = password.data(using: .utf8)!
        var status = SecItemUpdate(base as CFDictionary, [kSecValueData as String: data] as CFDictionary)
        if status == errSecItemNotFound {
            var add = base; add[kSecValueData as String] = data
            add[kSecAttrLabel as String] = "\(kAppName) (\(host))"
            status = SecItemAdd(add as CFDictionary, nil)
        }
        return status
    }
}

// MARK: - App

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate,
                         WKDownloadDelegate, WKScriptMessageHandler {
    var window: NSWindow!
    var webView: WKWebView!
    var authFailures = 0
    var mainFrameUnauthorized = false
    var loginShowing = false
    var evalTimer: Timer?
    var downloadNames: [ObjectIdentifier: URL] = [:]

    var activity: NSObjectProtocol?

    func applicationDidFinishLaunching(_ note: Notification) {
        Log.start()
        // No App Nap: model runs, imports and bag decoding must keep going while the window is
        // hidden or covered (App Nap throttles the app's timers and WebKit IPC). Idle sleep stays allowed.
        activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiatedAllowingIdleSystemSleep],
                                                         reason: "Studio model runs and imports run in the page")
        buildMenu()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1440, height: 900),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        window.title = kAppName
        window.minSize = NSSize(width: 900, height: 600)
        window.backgroundColor = NSColor(red: 10 / 255, green: 10 / 255, blue: 15 / 255, alpha: 1)
        window.delegate = self
        window.center()
        window.setFrameAutosaveName("StudioMain")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        if Log.enabled { startEvalWatcher() }
        // Scripted setup: ARACHNID_STUDIO_URL / ARACHNID_STUDIO_PASSWORD in the launch environment
        // are written to defaults / the Keychain by the app itself (never stored in the bundle).
        let env = ProcessInfo.processInfo.environment
        if let u = env["ARACHNID_STUDIO_URL"], !u.isEmpty { Settings.url = u }
        if let p = env["ARACHNID_STUDIO_PASSWORD"], !p.isEmpty {
            Log.write("keychain seeded from environment host=\(Settings.host) status=\(Keychain.save(user: Settings.user, host: Settings.host, password: p))")
        }

        if Keychain.password(user: Settings.user, host: Settings.host) == nil {
            makeWebView()
            showLogin(reason: "Sign in to the ARACHNID Splat Studio.")
        } else {
            makeWebView(); loadStudio()
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ note: Notification) { Log.write("terminating") }
    func windowWillClose(_ note: Notification) { Log.write("window closed") }

    // MARK: Web view

    func makeWebView() {
        webView?.removeFromSuperview()
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .default() // persistent: model cache, IndexedDB workspaces, SW registration
        config.limitsNavigationsToAppBoundDomains = Settings.isAppBound
        config.preferences.isElementFullscreenEnabled = true
        config.preferences.javaScriptCanOpenWindowsAutomatically = true
        // Keep model runs / imports going while the window is hidden, minimised or on another Space
        // (default policy throttles then suspends the page, which stalls the in-page WebGPU host).
        if #available(macOS 14.0, *) { config.preferences.inactiveSchedulingPolicy = .none }
        config.applicationNameForUserAgent = "Version/26.0 Safari/605.1.15 ARACHNIDSplatStudio/1.0"
        if Log.enabled {
            config.userContentController.add(self, name: "studioLog")
            config.userContentController.addUserScript(WKUserScript(source: Self.consoleHook, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        }
        let wv = WKWebView(frame: window.contentView!.bounds, configuration: config)
        wv.autoresizingMask = [.width, .height]
        wv.navigationDelegate = self
        wv.uiDelegate = self
        wv.allowsBackForwardNavigationGestures = false
        wv.setValue(false, forKey: "drawsBackground")
        if #available(macOS 13.3, *) { wv.isInspectable = Log.enabled || UserDefaults.standard.bool(forKey: "Inspectable") }
        window.contentView!.addSubview(wv)
        webView = wv
        Log.write("webview created host=\(Settings.host) appBound=\(Settings.isAppBound) limitsNav=\(config.limitsNavigationsToAppBoundDomains)")
    }

    func loadStudio() {
        guard let url = URL(string: Settings.url) else { return showLogin(reason: "The Studio URL is not valid.") }
        window.title = "\(kAppName) — \(url.host ?? "")"
        Log.write("load \(url.absoluteString)")
        webView.load(authorizedRequest(url))
    }

    /// The first navigation carries the Basic credential up front. Once the Studio's service
    /// worker is registered, WebKit routes the top-level navigation through it and a 401 there
    /// never reaches webView(_:didReceive:) — the page would show "Authentication required".
    func authorizedRequest(_ url: URL) -> URLRequest {
        var req = URLRequest(url: url)
        if url.host?.lowercased() == Settings.host, let pw = Keychain.password(user: Settings.user, host: Settings.host) {
            let token = Data("\(Settings.user):\(pw)".utf8).base64EncodedString()
            req.setValue("Basic \(token)", forHTTPHeaderField: "Authorization")
        }
        return req
    }

    /// Fallback if a main-frame 401 still slips through: a fetch from the page itself does
    /// raise the auth challenge (answered from the Keychain), after which a reload succeeds.
    func recoverFromUnauthorized() {
        authFailures += 1
        guard authFailures <= 2 else { return showLogin(reason: "The Studio keeps refusing the saved login.") }
        Log.write("main frame got 401 without a challenge; priming credentials from the page (attempt \(authFailures))")
        webView.callAsyncJavaScript("const r = await fetch(location.origin + '/', {cache: 'no-store'}); return r.status;", arguments: [:], in: nil, in: .page) { [weak self] result in
            guard let self else { return }
            Log.write("priming fetch -> \(result)")
            if case .success(let v) = result, (v as? Int) == 200 || (v as? NSNumber)?.intValue == 200 {
                self.webView.load(self.authorizedRequest(URL(string: Settings.url)!))
            } else if case .success = result {
                self.showLogin(reason: "The Studio rejected the saved login. Check the user and password.")
            }
        }
    }

    static let consoleHook = """
    (() => {
      const post = (level, args) => { try { window.webkit.messageHandlers.studioLog.postMessage({level, msg: args.map(a => { try { return typeof a === 'string' ? a : (a instanceof Error ? (a.stack || a.message) : JSON.stringify(a)); } catch { return String(a); } }).join(' ').slice(0, 4000)}); } catch {} };
      for (const level of ['log', 'info', 'warn', 'error', 'debug']) { const orig = console[level].bind(console); console[level] = (...args) => { post(level, args); orig(...args); }; }
      addEventListener('error', e => post('uncaught', [e.message, e.filename + ':' + e.lineno]));
      addEventListener('unhandledrejection', e => post('unhandledrejection', [e.reason]));
    })();
    """

    func userContentController(_ ucc: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any] else { return }
        Log.write("[js.\(body["level"] ?? "?")] \(body["msg"] ?? "")")
    }

    // MARK: Auth

    func webView(_ webView: WKWebView, didReceive challenge: URLAuthenticationChallenge,
                 completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        let space = challenge.protectionSpace
        let method = space.authenticationMethod
        guard method == NSURLAuthenticationMethodHTTPBasic || method == NSURLAuthenticationMethodHTTPDigest else {
            return completionHandler(.performDefaultHandling, nil)
        }
        let host = space.host.lowercased()
        Log.write("auth challenge \(method) host=\(host) realm=\(space.realm ?? "-") previousFailures=\(challenge.previousFailureCount)")
        guard host == Settings.host, challenge.previousFailureCount < 2,
              let password = Keychain.password(user: Settings.user, host: host) else {
            completionHandler(.cancelAuthenticationChallenge, nil)
            if host == Settings.host { DispatchQueue.main.async { self.showLogin(reason: "The Studio rejected the saved login. Check the user and password.") } }
            return
        }
        completionHandler(.useCredential, URLCredential(user: Settings.user, password: password, persistence: .forSession))
    }

    // MARK: Navigation

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if action.shouldPerformDownload { return decisionHandler(.download) }
        guard let url = action.request.url else { return decisionHandler(.cancel) }
        let scheme = url.scheme?.lowercased() ?? ""
        if ["blob", "data", "about"].contains(scheme) { return decisionHandler(.allow) }
        // Off-site main-frame navigations go to the default browser.
        if action.targetFrame?.isMainFrame ?? true, let host = url.host?.lowercased(), host != Settings.host {
            Log.write("external \(url.absoluteString)")
            NSWorkspace.shared.open(url)
            return decisionHandler(.cancel)
        }
        decisionHandler(.allow)
    }

    func webView(_ webView: WKWebView, decidePolicyFor response: WKNavigationResponse,
                 decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void) {
        if response.isForMainFrame, let http = response.response as? HTTPURLResponse {
            Log.write("main frame \(http.statusCode) \(http.url?.absoluteString ?? "-")")
            mainFrameUnauthorized = http.statusCode == 401
        }
        if let http = response.response as? HTTPURLResponse,
           let cd = http.value(forHTTPHeaderField: "Content-Disposition"), cd.lowercased().hasPrefix("attachment") {
            return decisionHandler(.download)
        }
        decisionHandler(response.canShowMIMEType ? .allow : .download)
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) { download.delegate = self }
    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) { download.delegate = self }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        Log.write("didFinish \(webView.url?.absoluteString ?? "-") title=\(webView.title ?? "-")")
        if mainFrameUnauthorized { mainFrameUnauthorized = false; recoverFromUnauthorized() } else if webView.url?.host != nil { authFailures = 0 }
    }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) { navFailed(error) }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) { navFailed(error) }
    func navFailed(_ error: Error) {
        let ns = error as NSError
        Log.write("navigation failed \(ns.domain) \(ns.code) \(ns.localizedDescription)")
        if ns.domain == NSURLErrorDomain && ns.code == NSURLErrorCancelled { return }
        if ns.domain == "WebKitErrorDomain" && ns.code == 102 { return } // frame load interrupted (download)
        let html = "<body style='background:#0a0a0f;color:#ddd;font:14px -apple-system;padding:48px'><h2>Could not reach the Studio</h2><p>\(ns.localizedDescription)</p><p>Press ⌘R to retry or ⌘K to change the URL.</p></body>"
        webView.loadHTMLString(html, baseURL: nil)
    }
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        Log.write("web content process terminated; reloading"); webView.reload()
    }

    // MARK: Downloads → ~/Downloads

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse, suggestedFilename: String,
                  completionHandler: @escaping (URL?) -> Void) {
        let dir = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first!
        let name = suggestedFilename.isEmpty ? "download" : suggestedFilename
        var dest = dir.appendingPathComponent(name)
        let base = (name as NSString).deletingPathExtension, ext = (name as NSString).pathExtension
        var n = 1
        while FileManager.default.fileExists(atPath: dest.path) {
            dest = dir.appendingPathComponent(ext.isEmpty ? "\(base) (\(n))" : "\(base) (\(n)).\(ext)"); n += 1
        }
        downloadNames[ObjectIdentifier(download)] = dest
        Log.write("download start \(dest.path)")
        completionHandler(dest)
    }
    func downloadDidFinish(_ download: WKDownload) {
        guard let dest = downloadNames.removeValue(forKey: ObjectIdentifier(download)) else { return }
        let size = (try? FileManager.default.attributesOfItem(atPath: dest.path)[.size] as? Int) ?? -1
        Log.write("download done \(dest.path) bytes=\(size)")
        DistributedNotificationCenter.default().post(name: .init("com.apple.DownloadFileFinished"), object: dest.path)
        let alert = NSAlert(); alert.messageText = "Downloaded \(dest.lastPathComponent)"
        alert.informativeText = "Saved to your Downloads folder."
        alert.addButton(withTitle: "OK"); alert.addButton(withTitle: "Show in Finder")
        alert.beginSheetModal(for: window) { r in if r == .alertSecondButtonReturn { NSWorkspace.shared.activateFileViewerSelecting([dest]) } }
    }
    func download(_ download: WKDownload, didFailWithError error: Error, resumeData: Data?) {
        let dest = downloadNames.removeValue(forKey: ObjectIdentifier(download))
        Log.write("download failed \(dest?.path ?? "-") \(error.localizedDescription)")
    }

    // MARK: UI delegate (new windows, file pickers, JS dialogs)

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = action.request.url {
            if url.host?.lowercased() == Settings.host { webView.load(action.request) } else { NSWorkspace.shared.open(url) }
        }
        return nil
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters, initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.canChooseFiles = true
        panel.beginSheetModal(for: window) { r in completionHandler(r == .OK ? panel.urls : nil) }
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping () -> Void) {
        let a = NSAlert(); a.messageText = message; a.addButton(withTitle: "OK")
        a.beginSheetModal(for: window) { _ in completionHandler() }
    }
    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping (Bool) -> Void) {
        let a = NSAlert(); a.messageText = message; a.addButton(withTitle: "OK"); a.addButton(withTitle: "Cancel")
        a.beginSheetModal(for: window) { r in completionHandler(r == .alertFirstButtonReturn) }
    }
    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (String?) -> Void) {
        let a = NSAlert(); a.messageText = prompt; a.addButton(withTitle: "OK"); a.addButton(withTitle: "Cancel")
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 300, height: 24)); field.stringValue = defaultText ?? ""
        a.accessoryView = field
        a.beginSheetModal(for: window) { r in completionHandler(r == .alertFirstButtonReturn ? field.stringValue : nil) }
    }

    // MARK: Login sheet

    func showLogin(reason: String) {
        guard !loginShowing, let window else { return }
        loginShowing = true
        let alert = NSAlert()
        alert.messageText = "Studio login"
        alert.informativeText = reason + "\nThe password is stored in your macOS Keychain."
        alert.icon = NSApp.applicationIconImage
        let urlField = NSTextField(string: Settings.url)
        let userField = NSTextField(string: Settings.user)
        let passField = NSSecureTextField(string: Keychain.password(user: Settings.user, host: Settings.host) ?? "")
        for f in [urlField, userField, passField] { f.translatesAutoresizingMaskIntoConstraints = false; f.widthAnchor.constraint(equalToConstant: 340).isActive = true }
        urlField.placeholderString = kDefaultURL; passField.placeholderString = "password"
        let grid = NSGridView(views: [[NSTextField(labelWithString: "URL"), urlField],
                                      [NSTextField(labelWithString: "User"), userField],
                                      [NSTextField(labelWithString: "Password"), passField]])
        grid.rowSpacing = 8; grid.column(at: 0).xPlacement = .trailing
        grid.frame = NSRect(x: 0, y: 0, width: 420, height: 90)
        alert.accessoryView = grid
        alert.addButton(withTitle: "Connect"); alert.addButton(withTitle: "Cancel")
        alert.window.initialFirstResponder = passField.stringValue.isEmpty ? passField : urlField
        alert.beginSheetModal(for: window) { [weak self] r in
            guard let self else { return }
            self.loginShowing = false
            guard r == .alertFirstButtonReturn else { return }
            var url = urlField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            if !url.contains("://") { url = "https://" + url }
            while url.hasSuffix("/") { url.removeLast() }
            let user = userField.stringValue.trimmingCharacters(in: .whitespaces)
            guard URL(string: url)?.host != nil, !user.isEmpty, !passField.stringValue.isEmpty else {
                DispatchQueue.main.async { self.showLogin(reason: "Enter the Studio URL, user and password.") }
                return
            }
            Settings.url = url
            Settings.user = user
            let status = Keychain.save(user: Settings.user, host: Settings.host, password: passField.stringValue)
            Log.write("login saved host=\(Settings.host) user=\(Settings.user) keychain=\(status)")
            self.makeWebView() // new config: app-bound flag depends on the host; also drops session credentials
            self.loadStudio()
        }
    }

    // MARK: Menu actions

    @objc func reload(_ sender: Any?) { if webView.url == nil || webView.url?.host == nil { loadStudio() } else { webView.reload() } }
    @objc func switchLogin(_ sender: Any?) { showLogin(reason: "Change the Studio URL or login.") }
    @objc func openInBrowser(_ sender: Any?) { if let u = webView.url ?? URL(string: Settings.url), u.host != nil { NSWorkspace.shared.open(u) } }
    @objc func goHome(_ sender: Any?) { loadStudio() }
    @objc func showLog(_ sender: Any?) { if Log.enabled { NSWorkspace.shared.activateFileViewerSelecting([Log.file]) } }

    @objc func clearCache(_ sender: Any?) {
        let a = NSAlert()
        a.messageText = "Clear cache?"
        a.informativeText = "Clears cached files, downloaded model weights and the Studio service worker. Saved workspaces and the library are kept. Models download again on next use."
        a.addButton(withTitle: "Clear Cache"); a.addButton(withTitle: "Cancel")
        a.beginSheetModal(for: window) { r in
            guard r == .alertFirstButtonReturn else { return }
            let types: Set<String> = [WKWebsiteDataTypeDiskCache, WKWebsiteDataTypeMemoryCache, WKWebsiteDataTypeFetchCache,
                                      WKWebsiteDataTypeServiceWorkerRegistrations, WKWebsiteDataTypeOfflineWebApplicationCache]
            WKWebsiteDataStore.default().removeData(ofTypes: types, modifiedSince: .distantPast) {
                Log.write("cache cleared"); self.loadStudio()
            }
        }
    }

    @objc func resetAllData(_ sender: Any?) {
        let a = NSAlert()
        a.messageText = "Reset all Studio data?"
        a.informativeText = "Deletes everything this app stored for the Studio: cache, model weights, saved workspaces, library and imported recordings list. This cannot be undone. Your Keychain login is kept."
        a.alertStyle = .critical
        a.addButton(withTitle: "Reset Everything"); a.addButton(withTitle: "Cancel")
        a.beginSheetModal(for: window) { r in
            guard r == .alertFirstButtonReturn else { return }
            WKWebsiteDataStore.default().removeData(ofTypes: WKWebsiteDataStore.allWebsiteDataTypes(), modifiedSince: .distantPast) {
                Log.write("all website data removed"); self.makeWebView(); self.loadStudio()
            }
        }
    }

    func buildMenu() {
        let main = NSMenu()
        func item(_ title: String, _ action: Selector?, _ key: String = "", _ mods: NSEvent.ModifierFlags = .command) -> NSMenuItem {
            let i = NSMenuItem(title: title, action: action, keyEquivalent: key); i.keyEquivalentModifierMask = mods; return i
        }
        let appMenu = NSMenu()
        appMenu.addItem(item("About \(kAppName)", #selector(NSApplication.orderFrontStandardAboutPanel(_:))))
        appMenu.addItem(.separator())
        appMenu.addItem(item("Clear Cache…", #selector(clearCache(_:))))
        appMenu.addItem(item("Reset All Studio Data…", #selector(resetAllData(_:))))
        appMenu.addItem(.separator())
        appMenu.addItem(item("Hide \(kAppName)", #selector(NSApplication.hide(_:)), "h"))
        appMenu.addItem(item("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]))
        appMenu.addItem(item("Show All", #selector(NSApplication.unhideAllApplications(_:))))
        appMenu.addItem(.separator())
        appMenu.addItem(item("Quit \(kAppName)", #selector(NSApplication.terminate(_:)), "q"))

        let edit = NSMenu(title: "Edit")
        edit.addItem(item("Undo", Selector(("undo:")), "z"))
        edit.addItem(item("Redo", Selector(("redo:")), "z", [.command, .shift]))
        edit.addItem(.separator())
        edit.addItem(item("Cut", #selector(NSText.cut(_:)), "x"))
        edit.addItem(item("Copy", #selector(NSText.copy(_:)), "c"))
        edit.addItem(item("Paste", #selector(NSText.paste(_:)), "v"))
        edit.addItem(item("Select All", #selector(NSText.selectAll(_:)), "a"))

        let studio = NSMenu(title: "Studio")
        studio.addItem(item("Reload", #selector(reload(_:)), "r"))
        studio.addItem(item("Go to Studio Home", #selector(goHome(_:)), "H", [.command, .shift]))
        studio.addItem(item("Switch URL / Login…", #selector(switchLogin(_:)), "k"))
        studio.addItem(item("Open in Browser", #selector(openInBrowser(_:)), "o", [.command, .shift]))
        studio.addItem(.separator())
        studio.addItem(item("Clear Cache…", #selector(clearCache(_:))))
        if Log.enabled { studio.addItem(item("Show Debug Log", #selector(showLog(_:)))) }

        let win = NSMenu(title: "Window")
        win.addItem(item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"))
        win.addItem(item("Zoom", #selector(NSWindow.performZoom(_:))))
        win.addItem(item("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control]))

        for (title, menu) in [(kAppName, appMenu), ("Edit", edit), ("Studio", studio), ("Window", win)] {
            let top = NSMenuItem(title: title, action: nil, keyEquivalent: ""); top.submenu = menu; main.addItem(top)
        }
        NSApp.mainMenu = main
        NSApp.windowsMenu = win
    }

    // MARK: Debug eval hook (only with debug logging on): drop <name>.js into
    // ~/Library/Logs/ARACHNID Splat Studio/eval/; it runs as an async function
    // body in the page and the JSON result lands in <name>.out.
    func startEvalWatcher() {
        let dir = Log.dir.appendingPathComponent("eval")
        let io = DispatchQueue(label: "eval-io")
        evalTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            io.async {
                guard let files = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) else { return }
                for f in files where f.pathExtension == "js" {
                    guard let src = try? String(contentsOf: f, encoding: .utf8) else { continue }
                    try? FileManager.default.removeItem(at: f)
                    let out = f.deletingPathExtension().appendingPathExtension("out")
                    DispatchQueue.main.async {
                        guard let self else { return }
                        let started = Date()
                        Log.write("eval \(f.lastPathComponent)")
                        self.webView.callAsyncJavaScript(src, arguments: [:], in: nil, in: .page) { result in
                            var text: String
                            switch result {
                            case .success(let v):
                                if let s = v as? String { text = s }
                                else if JSONSerialization.isValidJSONObject(v), let d = try? JSONSerialization.data(withJSONObject: v, options: [.prettyPrinted]) {
                                    text = String(data: d, encoding: .utf8)!
                                } else { text = String(describing: v) }
                            case .failure(let e): text = "ERROR: \(e)"
                            }
                            text += "\n// elapsed \(String(format: "%.2f", Date().timeIntervalSince(started))) s\n"
                            io.async { try? text.write(to: out, atomically: true, encoding: .utf8) }
                        }
                    }
                }
            }
        }
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
