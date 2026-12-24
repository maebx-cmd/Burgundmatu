import SwiftUI
import PhotosUI
import UniformTypeIdentifiers

/// Dateien-Auswahl; „asCopy“ funktioniert auch in LiveContainer zuverlässig
struct FilePicker: UIViewControllerRepresentable {
    let types: [UTType]
    let multiple: Bool
    let done: ([URL]) -> Void
    func makeUIViewController(context: Context) -> UIDocumentPickerViewController {
        let c = UIDocumentPickerViewController(forOpeningContentTypes: types, asCopy: true)
        c.allowsMultipleSelection = multiple
        c.delegate = context.coordinator
        return c
    }
    func updateUIViewController(_ c: UIDocumentPickerViewController, context: Context) {}
    func makeCoordinator() -> Co { Co(done) }
    final class Co: NSObject, UIDocumentPickerDelegate {
        let done: ([URL]) -> Void
        init(_ d: @escaping ([URL]) -> Void) { done = d }
        func documentPicker(_ c: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) { done(urls) }
    }
}

/// Fotos-Auswahl (keine Berechtigung nötig)
struct MediaPicker: UIViewControllerRepresentable {
    let images: Bool
    let limit: Int
    let started: () -> Void
    let done: ([URL], Int) -> Void          // Dateien, Anzahl fehlgeschlagen
    func makeUIViewController(context: Context) -> PHPickerViewController {
        var c = PHPickerConfiguration()
        c.filter = images ? .any(of: [.images, .videos]) : .videos
        c.selectionLimit = limit
        c.preferredAssetRepresentationMode = .current
        let v = PHPickerViewController(configuration: c)
        v.delegate = context.coordinator
        return v
    }
    func updateUIViewController(_ c: PHPickerViewController, context: Context) {}
    func makeCoordinator() -> Co { Co(self) }
    final class Co: NSObject, PHPickerViewControllerDelegate {
        let p: MediaPicker
        init(_ p: MediaPicker) { self.p = p }
        func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
            picker.dismiss(animated: true)
            guard !results.isEmpty else { return }
            p.started()
            let group = DispatchGroup(), lock = NSLock()
            var out = [URL?](repeating: nil, count: results.count)
            for (i, r) in results.enumerated() {
                let ip = r.itemProvider
                let type: UTType = ip.hasItemConformingToTypeIdentifier(UTType.movie.identifier) ? .movie : .image
                group.enter()
                ip.loadFileRepresentation(forTypeIdentifier: type.identifier) { url, _ in
                    defer { group.leave() }
                    guard let url, let u = try? Store.adopt(url) else { return }      // Quelle verschwindet nach dem Rücksprung
                    lock.lock(); out[i] = u; lock.unlock()
                }
            }
            group.notify(queue: .main) { [p] in
                let ok = out.compactMap { $0 }
                p.done(ok, out.count - ok.count)
            }
        }
    }
}

struct ShareSheet: UIViewControllerRepresentable {
    let url: URL
    func makeUIViewController(context: Context) -> UIActivityViewController { UIActivityViewController(activityItems: [url], applicationActivities: nil) }
    func updateUIViewController(_ c: UIActivityViewController, context: Context) {}
}
struct ShareItem: Identifiable { let url: URL; var id: String { url.path } }
