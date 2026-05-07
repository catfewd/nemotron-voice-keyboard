LOCAL_PATH := $(call my-dir)
include $(CLEAR_VARS)
LOCAL_MODULE := parakeet_c_backend
LOCAL_SRC_FILES := jni_bridge.c
LOCAL_LDLIBS := -llog
include $(BUILD_SHARED_LIBRARY)
