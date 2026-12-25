import SwiftUI
import Photos
import UniformTypeIdentifiers

struct Clip: Identifiable, Equatable {
    let id = UUID()
    let path: String
    let name: String
    let info: ClipInfo
    var thumb: UIImage?
    var result: ClipResult?
    var alpha: Double = 0          // Regler
    var strength: Double = 1
    var denoise: Double = 0.5
    var crop = true                // nur wirksam, wenn der Inhalt in einem Fenster liegt
    var exported: URL?
    var savedToPhotos = false

    /// -1 = genaue Schätzung verwenden, solange der Regler nicht verändert wurde
    var alphaParam: Float {
        guard let r = result else { return -1 }
        return abs(alpha - Double(r.alpha)) < 0.0051 ? -1 : Float(alpha)
    }
    var duration: Double { info.fps > 0 ? Double(info.frames) / info.fps : 0 }
    static func == (a: Clip, b: Clip) -> Bool {
        a.id == b.id && a.result === b.result && a.alpha == b.alpha && a.strength == b.strength
            && a.denoise == b.denoise && a.crop == b.crop && a.exported == b.exported && a.savedToPhotos == b.savedToPhotos && a.thumb === b.thumb
    }
}

struct Reference: Equatable {
    let path: String
    let name: String
    let isImage: Bool
    var thumb: UIImage?
}

@MainActor
final class Store: ObservableObject {
    @Published var clips: [Clip] = []
    @Published var reference: Reference?
    @Published var kind = 0
    @Published var joint = true
    @Published var busy = false
    @Published var importing = 0
    @Published var progress = 0.0
    @Published var message = ""
    @Published var alert: String?
    let engine = CoreEngine()
    static let folder: URL = {
        let u = FileManager.default.temporaryDirectory.appendingPathComponent("Clips", isDirectory: true)
        try? FileManager.default.removeItem(at: u)          // Reste vom letzten Start
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }()

    // MARK: Dateien übernehmen
    nonisolated static func adopt(_ src: URL, move: Bool = false) throws -> URL {
        let dir = folder.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let dst = dir.appendingPathComponent(src.lastPathComponent)
        let ok = src.startAccessingSecurityScopedResource()
        defer { if ok { src.stopAccessingSecurityScopedResource() } }
        if move { try FileManager.default.moveItem(at: src, to: dst) } else { try FileManager.default.copyItem(at: src, to: dst) }
        return dst
    }

    func addClips(_ urls: [URL]) async {
        importing += 1
        defer { importing -= 1 }
        var bad: [String] = []
        for u in urls {
            let c = await Task.detached { () -> Clip? in
                guard let info = CoreEngine.info(for: u.path) else { return nil }
                return Clip(path: u.path, name: u.deletingPathExtension().lastPathComponent, info: info,
                            thumb: CoreEngine.thumbnail(u.path))
            }.value
            if let c { clips.append(c) } else { bad.append(u.lastPathComponent) }
        }
        if !bad.isEmpty { alert = "Nicht lesbar: " + bad.joined(separator: ", ") }
    }

    func setReference(_ u: URL) async {
        importing += 1
        defer { importing -= 1 }
        let isImage = UTType(filenameExtension: u.pathExtension)?.conforms(to: .image) == true
        let thumb = await Task.detached { () -> UIImage? in
            isImage ? await UIImage(contentsOfFile: u.path)?.byPreparingThumbnail(ofSize: CGSize(width: 160, height: 160))
                : CoreEngine.thumbnail(u.path)
        }.value
        guard thumb != nil else { alert = "Diese Datei kann nicht gelesen werden."; return }
        reference = Reference(path: u.path, name: u.lastPathComponent, isImage: isImage, thumb: thumb)
    }

    func remove(_ ids: Set<UUID>) {
        for c in clips where ids.contains(c.id) {
            engine.forget(c.path)
            try? FileManager.default.removeItem(at: URL(fileURLWithPath: c.path).deletingLastPathComponent())
        }
        clips.removeAll { ids.contains($0.id) }
    }

    // MARK: Arbeit
    private func work(_ body: @escaping (@escaping (Double, String) -> Void) throws -> Void) async -> Bool {
        busy = true
        progress = 0
        message = "Starte …"
        UIApplication.shared.isIdleTimerDisabled = true
        let bg = UIApplication.shared.beginBackgroundTask()
        defer {
            busy = false
            UIApplication.shared.isIdleTimerDisabled = false
            UIApplication.shared.endBackgroundTask(bg)
        }
        let last = LastTick()
        do {
            try await Task.detached(priority: .userInitiated) {
                try body { p, m in
                    guard last.due() else { return }
                    Task { @MainActor in self.progress = p; self.message = m }
                }
            }.value
            return true
        } catch {
            let e = error as NSError
            if e.code != 2 { alert = e.localizedDescription }       // 2 = selbst abgebrochen
            return false
        }
    }

    func analyse() async {
        guard !clips.isEmpty, !busy else { return }
        let paths = clips.map(\.path), ref = reference, k = kind, j = joint, eng = engine
        let box = Box<[String: ClipResult]>()
        for i in clips.indices { clips[i].result = nil; clips[i].exported = nil; clips[i].savedToPhotos = false }
        guard await work({ prog in
            box.value = try eng.analyse(paths, reference: ref?.path, referenceIsImage: ref?.isImage ?? false,
                                        kind: k, joint: j, progress: prog)
        }) else { return }
        for i in clips.indices {
            guard let r = box.value?[clips[i].path] else { continue }
            clips[i].result = r
            clips[i].alpha = Double(r.alpha)
            clips[i].strength = 1
            clips[i].denoise = 0.5
            clips[i].crop = true
        }
        if clips.contains(where: { $0.result?.approximate == true }) {
            alert = "Bei mindestens einem Clip liegt ein bewegtes Overlay, das sich nicht wiederholt. Dann lassen sich nur stehende Teile abschwächen.\n\nBesser wird es mit dem Original-Overlay (Länge egal) oder mit mindestens 3 Clips, die dasselbe Overlay haben."
        }
    }

    func export(_ ids: [UUID], toPhotos: Bool) async {
        let list = clips.filter { ids.contains($0.id) && $0.result?.ok == true }
        guard !list.isEmpty, !busy else { return }
        if toPhotos {
            let s = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
            guard s == .authorized || s == .limited else {
                alert = "Bitte in den Einstellungen erlauben, Videos in Fotos zu sichern – oder über „Teilen“ speichern."
                return
            }
        }
        let eng = engine
        for (n, c) in list.enumerated() {
            let dst = URL(fileURLWithPath: c.path).deletingLastPathComponent().appendingPathComponent(c.name + "_bearbeitet.mp4")
            let pre = list.count > 1 ? "[\(n + 1)/\(list.count)] " : ""
            guard await work({ prog in
                try eng.exportVideo(c.path, to: dst.path, alpha: c.alphaParam, strength: Float(c.strength),
                                    denoise: Float(c.denoise), crop: c.crop) { p, m in prog(p, pre + m) }
            }) else { return }
            var saved = false
            if toPhotos {
                do {
                    try await PHPhotoLibrary.shared().performChanges { PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: dst) }
                    saved = true
                } catch { alert = "Sichern in Fotos fehlgeschlagen: \(error.localizedDescription)" }
            }
            if let i = clips.firstIndex(where: { $0.id == c.id }) { clips[i].exported = dst; clips[i].savedToPhotos = saved }
        }
    }

    func exportLayer(_ c: Clip) async -> URL? {
        let eng = engine
        let dst = URL(fileURLWithPath: c.path).deletingLastPathComponent().appendingPathComponent(c.name + "_overlay.mp4")
        let ok = await work { prog in try eng.exportLayer(c.path, to: dst.path, progress: prog) }
        return ok ? dst : nil
    }
}

final class Box<T>: @unchecked Sendable { var value: T? }

/// Höchstens ~12 Aktualisierungen pro Sekunde an die Oberfläche geben
final class LastTick: @unchecked Sendable {
    private var t = Date.distantPast
    private let lock = NSLock()
    func due() -> Bool {
        lock.lock(); defer { lock.unlock() }
        let n = Date()
        guard n.timeIntervalSince(t) > 0.08 else { return false }
        t = n
        return true
    }
}
