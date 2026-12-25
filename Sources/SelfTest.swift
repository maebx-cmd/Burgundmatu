#if targetEnvironment(simulator)
import SwiftUI

/// Nur im Simulator: Durchlauf mit Testdateien für die automatische Prüfung
@MainActor enum SelfTest {
    static func run(_ s: Store) async {
        guard let dir = ProcessInfo.processInfo.environment["TESTDIR"] else { return }
        let d = URL(fileURLWithPath: dir)
        func log(_ t: String) {
            let u = d.appendingPathComponent("log.txt"); let old = (try? String(contentsOf: u, encoding: .utf8)) ?? ""
            try? (old + t + "\n").write(to: u, atomically: true, encoding: .utf8)
        }
        func wait(_ n: String) async { try? "".write(to: d.appendingPathComponent("shot_\(n)"), atomically: true, encoding: .utf8); try? await Task.sleep(for: .seconds(6)) }
        await wait("1_leer")
        for (clip, ref) in [("a.mp4", "ref.mp4"), ("hoch.mp4", "ref.mp4"), ("bild.mp4", "ref.png"), ("fenster.mp4", ""), ("loop.mp4", "")] {
            s.remove(Set(s.clips.map(\.id))); s.reference = nil; s.alert = nil
            do {
                await s.addClips([try Store.adopt(d.appendingPathComponent(clip))])
                if !ref.isEmpty { await s.setReference(try Store.adopt(d.appendingPathComponent(ref))) }
            } catch { log("\(clip): \(error)"); continue }
            let t = Date(); await s.analyse()
            log("\(clip): \(s.clips.first?.result?.text ?? "-") | \(s.alert ?? "") | \(Int(Date().timeIntervalSince(t))) s")
            if clip == "a.mp4" { await wait("2_liste"); NotificationCenter.default.post(name: .init("open"), object: nil); await wait("3_detail") }
            guard let c = s.clips.first, c.result?.ok == true else { continue }
            let t2 = Date(); await s.export([c.id], toPhotos: false)
            if let u = s.clips.first?.exported { try? FileManager.default.copyItem(at: u, to: d.appendingPathComponent("out_" + clip)); log("  Export \(Int(Date().timeIntervalSince(t2))) s") } else { log("  Export fehlgeschlagen: \(s.alert ?? "")") }
            if c.result?.exportable == true, let u = await s.exportLayer(c) { try? FileManager.default.copyItem(at: u, to: d.appendingPathComponent("out_layer.mp4")) }
        }
        log("ENDE")
    }
}
#endif
