#ifndef BAREKRNL_H
#define BAREKRNL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BarekrnlHandle BarekrnlHandle;

BarekrnlHandle* barekrnl_init(const char* model_path, int use_hip, int strict_kv);
char* barekrnl_generate_text(BarekrnlHandle* handle, const char* prompt, size_t max_tokens, float temperature);
void barekrnl_free_str(char* s);
void barekrnl_free(BarekrnlHandle* handle);

#ifdef __cplusplus
}
#endif

#endif
