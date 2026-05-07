# Nemotron Voice Keyboard for Android

An offline, private, on-device voice transcription keyboard and live subtitle application powered by a native C Parakeet Unified EN 0.6B mixed-C INT8/4 backend (self-contained ONNX pair).

## Overview

This project provides a seamless voice typing experience for Android users who value privacy and performance. By running a self-contained Parakeet Unified model locally on your device, transcription is fast, works without an internet connection, and ensures your voice data never leaves your hardware.

## Features

- Real-time streaming transcription.
- Automatic keyboard switching: Reverts to your previous keyboard immediately after you finish speaking.
- System-wide integration: Registered as a standard Android Voice Input provider.
- Forced Dark Mode support for high-visibility environments.
- Live Subtitles: Capture and caption any audio playing on your device in real-time.

## Credits and Acknowledgments

I am catfewd. I am not a programmer, and I do not have a background in software development. This project was made possible only through the incredible work of the following individuals and teams:

- **altunenes**: The creator of [parakeet-rs](https://github.com/altunenes/parakeet-rs).
- **Notune**: The creator of the [android_transcribe_app](https://github.com/notune/android_transcribe_app) (the original architecture).
- **lokkju**: Responsible for the [quantization](https://huggingface.co/lokkju/nemotron-speech-streaming-en-0.6b-int8) of the Nemotron-3 0.6B model into the INT8 format used here.
- **Microsoft / pykeio**: The developers of the [ONNX Runtime (ort)](https://github.com/pykeio/ort) Rust bindings.
- **Rust Audio Team**: The developers of [CPAL](https://github.com/RustAudio/cpal), used for cross-platform audio handling.

## Privacy First

This project is built with anonymity and privacy as its core values. To protect the developer's identity and maintain the integrity of this "Privacy First" mission, no donations or payments are currently being accepted. The best way to support the project is to use it, share it, and contribute to the code.

## Installation

Download the latest version from the [Releases](https://github.com/catfewd/nemotron-voice-keyboard/releases) page.

1. Install the `Nemotron_Voice_Keyboard.apk`.
2. Follow the in-app instructions to enable the Nemotron Keyboard.
3. (Optional) Set Nemotron as your system-wide Voice Input app in: System Settings > Language & region > Speech > Voice input.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---
Keywords: NVIDIA Parakeet Unified, Android Voice Keyboard, Offline ASR, On-device Speech to Text, Private Dictation, Parakeet Unified EN 0.6B, mixed-C INT8/4, Rust Android App.


## Backend Architecture

This branch migrates runtime inference to a Java + native C integration. Rust crates are no longer part of the runtime path; the app loads `libparakeet_c_backend.so` directly from `jniLibs`.
