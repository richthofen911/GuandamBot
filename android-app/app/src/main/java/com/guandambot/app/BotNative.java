package com.guandambot.app;

final class BotNative {
    static { System.loadLibrary("guandan_android"); }
    static native String start(String directory, int port, boolean lan, int seconds);
    static native void stop();
}
