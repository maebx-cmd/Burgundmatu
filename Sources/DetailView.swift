import SwiftUI

struct DetailView: View {
    let id: UUID
    @EnvironmentObject var store: Store
    @State private var frame = 0.0
    @State private var view = 0
    @State private var image: UIImage?
    @State private var share: ShareItem?
    @State private var pending: Task<Void, Never>?
    @State private var holding = false

    private var index: Int? { store.clips.firstIndex { $0.id == id } }

    var body: some View {
        if let i = index { content(i) } else { ContentUnavailableView("Clip entfernt", systemImage: "film") }
    }

    private func content(_ i: Int) -> some View {
        let c = store.clips[i], ok = c.result?.ok == true
        return ScrollView {
            VStack(spacing: 18) {
                ZStack {
                    Color.black
                    if let image { Image(uiImage: image).resizable().scaledToFit() } else { ProgressView().tint(.white) }
                }
                .aspectRatio(CGFloat(max(1, c.info.width)) / CGFloat(max(1, c.info.height)), contentMode: .fit)
                .frame(maxHeight: 460)
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(alignment: .topLeading) { if holding { Text("Original").font(.caption.weight(.semibold)).padding(6).background(.ultraThinMaterial, in: Capsule()).padding(8) } }
                .onLongPressGesture(minimumDuration: 0.15, maximumDistance: 40) {} onPressingChanged: { p in if ok { holding = p; refresh(0) } }
                .accessibilityLabel("Vorschau. Gedrückt halten zeigt das Original.")

                VStack(spacing: 4) {
                    Slider(value: $frame, in: 0...Double(max(1, c.info.frames - 2)))
                        .accessibilityLabel("Position im Clip")
                    HStack {
                        Text(time(frame / max(1, c.info.fps)))
                        Spacer()
                        Text(time(c.duration))
                    }
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }

                if ok {
                    Picker("Ansicht", selection: $view) { Text("Ergebnis").tag(0); Text("Original").tag(1); Text("Overlay").tag(2) }.pickerStyle(.segmented)
                }
                if let r = c.result { Text(r.text).font(.footnote).foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading) }
                else { Text("Zuerst auf der Startseite „Overlay erkennen“ antippen.").font(.footnote).foregroundStyle(.secondary) }

                if ok {
                    VStack(spacing: 14) {
                        row("Deckkraft", $store.clips[i].alpha, 0.01...0.95)
                        row("Overlay-Stärke", $store.clips[i].strength, 0.5...1.5)
                        row("Entrauschen", $store.clips[i].denoise, 0...1)
                        if c.result?.windowed == true { Toggle("Auf den Inhalt zuschneiden", isOn: $store.clips[i].crop).font(.subheadline) }
                        HStack(alignment: .top) {
                            Text("Bleiben Konturen sichtbar, Stärke erhöhen. Wirken sie umgekehrt, verringern.").font(.caption).foregroundStyle(.secondary)
                            Spacer()
                            Button("Zurücksetzen") { store.clips[i].alpha = Double(c.result?.alpha ?? 0); store.clips[i].strength = 1; store.clips[i].denoise = 0.5 }.font(.caption.weight(.semibold))
                        }
                    }
                    .padding(16)
                    .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .disabled(store.busy)

                    if store.busy { BusyBar() } else {
                        VStack(spacing: 10) {
                            Button { Task { await store.export([id], toPhotos: true) } } label: { Text(c.savedToPhotos ? "Gesichert – erneut sichern" : "In Fotos sichern").frame(maxWidth: .infinity) }.buttonStyle(PrimaryStyle(filled: true))
                            Button { Task { await store.export([id], toPhotos: false); if let u = store.clips.first(where: { $0.id == id })?.exported { share = ShareItem(url: u) } } } label: { Text("Exportieren und teilen").frame(maxWidth: .infinity) }.buttonStyle(PrimaryStyle(filled: false))
                            if c.result?.exportable == true {
                                Button { Task { if let u = await store.exportLayer(c) { share = ShareItem(url: u) } } } label: { Text("Overlay-Video teilen").frame(maxWidth: .infinity) }.buttonStyle(PrimaryStyle(filled: false))
                            }
                        }
                    }
                }
            }
            .padding(16)
        }
        .background(Color(.systemGroupedBackground))
        .navigationTitle(c.name).navigationBarTitleDisplayMode(.inline)
        .sheet(item: $share) { ShareSheet(url: $0.url).presentationDetents([.medium, .large]) }
        .onAppear { if frame == 0 { frame = Double(c.info.frames / 3) }; refresh(0) }
        .onChange(of: frame) { refresh(60) }
        .onChange(of: view) { refresh(0) }
        .onChange(of: [c.alpha, c.strength, c.denoise]) { refresh(60) }
        .onChange(of: c.crop) { refresh(0) }
        .onChange(of: store.busy) { if !store.busy { refresh(0) } }
    }

    private func row(_ t: String, _ v: Binding<Double>, _ r: ClosedRange<Double>) -> some View {
        VStack(spacing: 2) {
            HStack { Text(t).font(.subheadline); Spacer(); Text("\(Int((v.wrappedValue * 100).rounded())) %").font(.subheadline.monospacedDigit()).foregroundStyle(.secondary) }
            Slider(value: v, in: r).accessibilityLabel(t)
        }
    }
    private func time(_ s: Double) -> String { String(format: "%d:%04.1f", Int(s) / 60, s.truncatingRemainder(dividingBy: 60)) }

    private func refresh(_ ms: Int) {
        guard let i = index, !store.busy else { return }
        pending?.cancel()
        let c = store.clips[i], f = Int(frame), v = c.result?.ok == true ? (holding ? 1 : view) : 1, eng = store.engine
        pending = Task {
            if ms > 0 { try? await Task.sleep(for: .milliseconds(ms)) }
            guard !Task.isCancelled else { return }
            let im = await Task.detached(priority: .userInitiated) {
                eng.preview(c.path, frame: f, view: v, alpha: c.alphaParam, strength: Float(c.strength), denoise: Float(c.denoise), crop: c.crop)
            }.value
            if !Task.isCancelled, let im { image = im }
        }
    }
}
