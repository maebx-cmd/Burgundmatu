import SwiftUI
import UniformTypeIdentifiers

struct HomeView: View {
    enum Sheet: Int, Identifiable { case clipsPhotos, clipsFiles, refPhotos, refFiles; var id: Int { rawValue } }
    @EnvironmentObject var store: Store
    @State private var sheet: Sheet?
    @State private var path: [UUID] = []

    private var ready: [UUID] { store.clips.filter { $0.result?.ok == true }.map(\.id) }

    var body: some View {
        NavigationStack(path: $path) {
            List {
                clipSection
                referenceSection
                optionSection
            }
            .navigationTitle("Burgundmatu")
            .toolbar { ToolbarItem(placement: .primaryAction) { addMenu } }
            .navigationDestination(for: UUID.self) { DetailView(id: $0) }
            .safeAreaInset(edge: .bottom) { bottomBar }
        }
        .sheet(item: $sheet) { s in picker(s).ignoresSafeArea() }
        .alert("Hinweis", isPresented: Binding(get: { store.alert != nil }, set: { if !$0 { store.alert = nil } })) {
            Button("OK", role: .cancel) {}
        } message: { Text(store.alert ?? "") }
        #if targetEnvironment(simulator)
        .onReceive(NotificationCenter.default.publisher(for: .init("open"))) { _ in path = store.clips.first.map { [$0.id] } ?? [] }
        #endif
    }

    private var addMenu: some View {
        Menu {
            Button { sheet = .clipsPhotos } label: { Label("Aus Fotos", systemImage: "photo.on.rectangle") }
            Button { sheet = .clipsFiles } label: { Label("Aus Dateien", systemImage: "folder") }
        } label: { Label("Videos hinzufügen", systemImage: "plus") }
        .disabled(store.busy)
    }

    @ViewBuilder private var clipSection: some View {
        Section {
            if store.clips.isEmpty {
                VStack(spacing: 14) {
                    Image(systemName: "film.stack").font(.system(size: 40, weight: .light)).foregroundStyle(Color.wine)
                    Text("Noch keine Videos").font(.headline)
                    HStack {
                        Button("Aus Fotos") { sheet = .clipsPhotos }
                        Button("Aus Dateien") { sheet = .clipsFiles }
                    }
                    .buttonStyle(.bordered)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 20)
            }
            ForEach(store.clips) { c in
                NavigationLink(value: c.id) { ClipRow(clip: c) }
                    .swipeActions { if !store.busy { Button("Entfernen", role: .destructive) { store.remove([c.id]) } } }
            }
            if store.importing > 0 { HStack(spacing: 10) { ProgressView(); Text("Wird geladen …").foregroundStyle(.secondary) } }
        } header: { Text("Videos") }
    }

    private var referenceSection: some View {
        Section {
            if let r = store.reference {
                HStack(spacing: 12) {
                    Thumb(image: r.thumb)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(r.name).lineLimit(1).truncationMode(.middle)
                        Text(r.isImage ? "Bild" : "Video").font(.footnote).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button { store.reference = nil } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary) }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Original-Overlay entfernen")
                }
            } else {
                Menu {
                    Button { sheet = .refPhotos } label: { Label("Aus Fotos", systemImage: "photo.on.rectangle") }
                    Button { sheet = .refFiles } label: { Label("Aus Dateien", systemImage: "folder") }
                } label: { Label("Bild oder Video wählen", systemImage: "square.on.square.dashed") }
            }
        } header: { Text("Original-Overlay (falls vorhanden)") } footer: {
            Text("Länge, Ausschnitt, Größe und Tempo sind egal, das wird selbst gefunden.")
        }
        .disabled(store.busy)
    }

    private var optionSection: some View {
        Section {
            Picker("Overlay ist ein", selection: $store.kind) {
                Text("Automatisch").tag(0)
                Text("Standbild").tag(1)
                Text("Video").tag(2)
            }
            .disabled(store.reference != nil)
            Toggle("Gleiches Overlay in allen Clips", isOn: $store.joint).disabled(store.reference != nil || store.clips.count < 2)
        } header: { Text("Erkennung") }
        .disabled(store.busy)
    }

    @ViewBuilder private var bottomBar: some View {
        if !store.clips.isEmpty {
            VStack(spacing: 10) {
                if store.busy {
                    BusyBar()
                } else {
                    HStack(spacing: 10) {
                        Button { Task { await store.analyse() } } label: { Text(ready.isEmpty ? "Overlay erkennen" : "Neu erkennen").frame(maxWidth: .infinity) }
                            .buttonStyle(PrimaryStyle(filled: ready.isEmpty))
                        if !ready.isEmpty {
                            Button { Task { await store.export(ready, toPhotos: true) } } label: { Text(ready.count == 1 ? "In Fotos sichern" : "Alle sichern").frame(maxWidth: .infinity) }
                                .buttonStyle(PrimaryStyle(filled: true))
                        }
                    }
                    .disabled(store.importing > 0)
                }
            }
            .padding(.horizontal, 16).padding(.vertical, 12)
            .background(.bar)
        }
    }

    @ViewBuilder private func picker(_ s: Sheet) -> some View {
        switch s {
        case .clipsPhotos: MediaPicker(images: false, limit: 0, started: { store.importing += 1 }) { u, bad in finish(u, bad); Task { await store.addClips(u) } }
        case .clipsFiles: FilePicker(types: [.movie], multiple: true) { u in Task { await store.addClips(u.compactMap { try? Store.adopt($0) }) } }
        case .refPhotos: MediaPicker(images: true, limit: 1, started: { store.importing += 1 }) { u, bad in finish(u, bad); if let f = u.first { Task { await store.setReference(f) } } }
        case .refFiles: FilePicker(types: [.movie, .image], multiple: false) { u in if let f = u.first, let a = try? Store.adopt(f) { Task { await store.setReference(a) } } }
        }
    }
    private func finish(_ u: [URL], _ bad: Int) {
        store.importing -= 1
        if bad > 0 { store.alert = bad == 1 ? "Eine Datei konnte nicht geladen werden." : "\(bad) Dateien konnten nicht geladen werden." }
    }
}

struct BusyBar: View {
    @EnvironmentObject var store: Store
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(store.message).font(.footnote).foregroundStyle(.secondary).lineLimit(1)
                Spacer()
                Text("\(Int(store.progress * 100)) %").font(.footnote.monospacedDigit()).foregroundStyle(.secondary)
                Button("Abbrechen") { store.engine.cancel() }.font(.footnote.weight(.semibold))
            }
            ProgressView(value: store.progress)
            Text("Bitte die App bis zum Ende geöffnet lassen.").font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct PrimaryStyle: ButtonStyle {
    var filled: Bool
    @Environment(\.isEnabled) private var on
    func makeBody(configuration c: Configuration) -> some View {
        c.label.font(.headline).lineLimit(1).minimumScaleFactor(0.8).padding(.vertical, 13).padding(.horizontal, 8)
            .foregroundStyle(filled ? Color.white : Color.wine)
            .background(filled ? Color("Fill") : Color.wine.opacity(0.14), in: RoundedRectangle(cornerRadius: 13, style: .continuous))
            .opacity(on ? (c.isPressed ? 0.75 : 1) : 0.4)
    }
}

struct Thumb: View {
    let image: UIImage?
    var body: some View {
        Group { if let image { Image(uiImage: image).resizable().scaledToFill() } else { Color.secondary.opacity(0.2) } }
            .frame(width: 64, height: 48).clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
    }
}

struct ClipRow: View {
    let clip: Clip
    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Thumb(image: clip.thumb)
            VStack(alignment: .leading, spacing: 3) {
                Text(clip.name).lineLimit(1).truncationMode(.middle)
                Text(verbatim: "\(clip.info.width)×\(clip.info.height), \(Int(clip.duration.rounded())) s").font(.footnote).foregroundStyle(.secondary)
                if let r = clip.result {
                    Label { Text(r.text) } icon: { Image(systemName: r.ok ? (r.approximate ? "exclamationmark.circle" : "checkmark.circle.fill") : "xmark.circle").foregroundStyle(r.ok && !r.approximate ? Color.green : Color.orange) }
                        .font(.footnote).labelStyle(.titleAndIcon).fixedSize(horizontal: false, vertical: true)
                }
                if clip.savedToPhotos { Text("In Fotos gesichert").font(.footnote.weight(.semibold)).foregroundStyle(Color.wine) }
            }
        }
        .padding(.vertical, 2)
    }
}
