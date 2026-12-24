import SwiftUI

extension Color {
    static let wine = Color("AccentColor")
}

@main
struct BurgundmatuApp: App {
    @StateObject private var store = Store()
    var body: some Scene {
        WindowGroup {
            HomeView()
                .environmentObject(store)
                .tint(.wine)
                .task {
                    #if targetEnvironment(simulator)
                    await SelfTest.run(store)
                    #endif
                }
        }
    }
}
