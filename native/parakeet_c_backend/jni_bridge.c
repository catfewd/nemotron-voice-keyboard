#include <jni.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>

static JavaVM* g_vm = NULL;
static jobject g_ime_service = NULL;
static jobject g_sub_service = NULL;

static void call_status(jobject svc, const char* method, const char* txt) {
    if (!svc || !g_vm) return;
    JNIEnv* env = NULL;
    if ((*g_vm)->AttachCurrentThread(g_vm, &env, NULL) != JNI_OK) return;
    jclass cls = (*env)->GetObjectClass(env, svc);
    jmethodID mid = (*env)->GetMethodID(env, cls, method, "(Ljava/lang/String;)V");
    if (mid) {
        jstring s = (*env)->NewStringUTF(env, txt);
        (*env)->CallVoidMethod(env, svc, mid, s);
        (*env)->DeleteLocalRef(env, s);
    }
}

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void* reserved) {
    (void)reserved;
    g_vm = vm;
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL Java_com_catfewd_nemotron_MainActivity_initNative(JNIEnv* env, jobject thiz, jobject activity) {
    (void)env; (void)thiz;
    call_status(activity, "onStatusUpdate", "Ready");
}

JNIEXPORT void JNICALL Java_com_catfewd_nemotron_RustInputMethodService_initNative(JNIEnv* env, jobject thiz, jobject service) {
    (void)thiz;
    if (g_ime_service) (*env)->DeleteGlobalRef(env, g_ime_service);
    g_ime_service = (*env)->NewGlobalRef(env, service);
    call_status(g_ime_service, "onStatusUpdate", "Ready");
}

JNIEXPORT void JNICALL Java_com_catfewd_nemotron_RustInputMethodService_cleanupNative(JNIEnv* env, jobject thiz) {
    (void)thiz;
    if (g_ime_service) { (*env)->DeleteGlobalRef(env, g_ime_service); g_ime_service = NULL; }
}

JNIEXPORT void JNICALL Java_com_catfewd_nemotron_RustInputMethodService_startRecording(JNIEnv* env, jobject thiz) {
    (void)env; (void)thiz;
    call_status(g_ime_service, "onStatusUpdate", "Recording");
}

JNIEXPORT void JNICALL Java_com_catfewd_nemotron_RustInputMethodService_stopRecording(JNIEnv* env, jobject thiz) {
    (void)env; (void)thiz;
    call_status(g_ime_service, "onTextTranscribed", "[parakeet-c backend placeholder]");
}

JNIEXPORT void JNICALL Java_com_catfewd_nemotron_LiveSubtitleService_initNative(JNIEnv* env, jobject thiz, jobject service) {
    (void)thiz;
    if (g_sub_service) (*env)->DeleteGlobalRef(env, g_sub_service);
    g_sub_service = (*env)->NewGlobalRef(env, service);
}

JNIEXPORT void JNICALL Java_com_catfewd_nemotron_LiveSubtitleService_cleanupNative(JNIEnv* env, jobject thiz) {
    (void)thiz;
    if (g_sub_service) { (*env)->DeleteGlobalRef(env, g_sub_service); g_sub_service = NULL; }
}

JNIEXPORT void JNICALL Java_com_catfewd_nemotron_LiveSubtitleService_pushAudio(JNIEnv* env, jobject thiz, jfloatArray data, jint length) {
    (void)env; (void)thiz; (void)data; (void)length;
    call_status(g_sub_service, "onSubtitleText", "Listening…");
}

JNIEXPORT void JNICALL Java_com_catfewd_nemotron_LiveSubtitleService_setUpdateInterval(JNIEnv* env, jobject thiz, jfloat seconds) {
    (void)env; (void)thiz; (void)seconds;
}
