#if defined(_WIN32)
#  define DEMO_EXPORT __declspec(dllexport)
#else
#  define DEMO_EXPORT
#endif

DEMO_EXPORT const char *demo_hello_message(void) {
    return "hello-from-demo-native-library";
}

DEMO_EXPORT int demo_add(int a, int b) {
    return a + b;
}
