$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $env:ANDROID_NDK_HOME) { throw 'Set ANDROID_NDK_HOME to Android NDK r27c first.' }
$ndkBin = Join-Path $env:ANDROID_NDK_HOME 'toolchains/llvm/prebuilt/windows-x86_64/bin'
if (-not (Test-Path (Join-Path $ndkBin 'aarch64-linux-android26-clang.cmd'))) { throw 'Android NDK compiler not found.' }
$env:PATH = "$ndkBin;$env:PATH"
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = Join-Path $ndkBin 'aarch64-linux-android26-clang.cmd'
$env:CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER = Join-Path $ndkBin 'x86_64-linux-android26-clang.cmd'
Push-Location $root
try {
  foreach ($target in @('aarch64-linux-android','x86_64-linux-android')) {
    cargo build --release -p guandan-android --target $target
    if ($LASTEXITCODE -ne 0) { throw "Rust build failed: $target" }
  }
  Copy-Item target/aarch64-linux-android/release/libguandan_android.so android-app/app/src/main/jniLibs/arm64-v8a/ -Force
  Copy-Item target/x86_64-linux-android/release/libguandan_android.so android-app/app/src/main/jniLibs/x86_64/ -Force
} finally { Pop-Location }
Push-Location $PSScriptRoot
try { & ./gradlew.bat :app:assembleDebug; if ($LASTEXITCODE -ne 0) { throw 'Android build failed' } } finally { Pop-Location }
