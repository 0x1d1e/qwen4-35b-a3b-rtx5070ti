#include "mtmd.h"
#include "mtmd-helper.h"

struct mtmd_context { int dummy; };
struct mtmd_bitmap { int dummy; };
struct mtmd_image_tokens { int dummy; };
struct mtmd_input_chunk { int dummy; };
struct mtmd_input_chunks { int dummy; };
struct mtmd_batch { int dummy; };
struct mtmd_audio_stream { int dummy; };
struct mtmd_helper_gen_audio_ctx { int dummy; };
struct mtmd_helper_resampler { int dummy; };

MTMD_API const char * mtmd_default_marker(void) { return nullptr; }
MTMD_API struct mtmd_context_params mtmd_context_params_default(void) { struct mtmd_context_params r{}; return r; }
MTMD_API mtmd_context * mtmd_init_from_file(const char * mmproj_fname, const struct llama_model * text_model, const struct mtmd_context_params ctx_params) { return nullptr; }
MTMD_API void mtmd_free(mtmd_context * ctx) {}
MTMD_API bool mtmd_decode_use_non_causal(const mtmd_context * ctx, const mtmd_input_chunk * chunk) { return false; }
MTMD_API bool mtmd_decode_use_mrope(const mtmd_context * ctx) { return false; }
MTMD_API bool mtmd_support_vision(const mtmd_context * ctx) { return false; }
MTMD_API bool mtmd_support_audio(const mtmd_context * ctx) { return false; }
MTMD_API int mtmd_get_audio_sample_rate(const mtmd_context * ctx) { return 0; }
MTMD_API struct mtmd_video_config mtmd_get_video_config(const mtmd_context * ctx, int32_t src_width, int32_t src_height, int32_t src_n_frames, float src_fps) { struct mtmd_video_config r{}; return r; }
MTMD_API const char * mtmd_get_marker(const mtmd_context * ctx) { return nullptr; }
MTMD_API mtmd_bitmap * mtmd_bitmap_init(uint32_t nx, uint32_t ny, const unsigned char * data) { return nullptr; }
MTMD_API mtmd_bitmap * mtmd_bitmap_init_from_audio(size_t n_samples, const float * data) { return nullptr; }
MTMD_API uint32_t mtmd_bitmap_get_nx(const mtmd_bitmap * bitmap) { return 0; }
MTMD_API uint32_t mtmd_bitmap_get_ny(const mtmd_bitmap * bitmap) { return 0; }
MTMD_API const unsigned char * mtmd_bitmap_get_data(const mtmd_bitmap * bitmap) { return nullptr; }
MTMD_API size_t mtmd_bitmap_get_n_bytes(const mtmd_bitmap * bitmap) { return 0; }
MTMD_API bool mtmd_bitmap_is_audio(const mtmd_bitmap * bitmap) { return false; }
MTMD_API bool mtmd_bitmap_is_voice(const mtmd_bitmap * bitmap) { return false; }
MTMD_API void mtmd_bitmap_free(mtmd_bitmap * bitmap) {}
MTMD_API const char * mtmd_bitmap_get_id(const mtmd_bitmap * bitmap) { return nullptr; }
MTMD_API void mtmd_bitmap_set_id(mtmd_bitmap * bitmap, const char * id) {}
MTMD_API void mtmd_bitmap_set_mergeable(mtmd_bitmap * bitmap, bool mergeable) {}
MTMD_API void mtmd_bitmap_set_is_video(mtmd_bitmap * bitmap, bool is_video) {}
MTMD_API void mtmd_bitmap_set_transcript(mtmd_bitmap * bitmap, const char * transcript) {}
MTMD_API mtmd_bitmap * mtmd_bitmap_init_lazy(const mtmd_context * ctx, const char * id, void * user_data, mtmd_bitmap_lazy_callback callback) { return nullptr; }
MTMD_API mtmd_input_chunks * mtmd_input_chunks_init(void) { return nullptr; }
MTMD_API size_t mtmd_input_chunks_size(const mtmd_input_chunks * chunks) { return 0; }
MTMD_API const mtmd_input_chunk * mtmd_input_chunks_get(const mtmd_input_chunks * chunks, size_t idx) { return nullptr; }
MTMD_API void mtmd_input_chunks_free(mtmd_input_chunks * chunks) {}
MTMD_API enum mtmd_input_chunk_type mtmd_input_chunk_get_type(const mtmd_input_chunk * chunk) { return (enum mtmd_input_chunk_type)0; }
MTMD_API const llama_token * mtmd_input_chunk_get_tokens_text(const mtmd_input_chunk * chunk, size_t * n_tokens_output) { return nullptr; }
MTMD_API const mtmd_image_tokens * mtmd_input_chunk_get_tokens_image(const mtmd_input_chunk * chunk) { return nullptr; }
MTMD_API size_t mtmd_input_chunk_get_n_tokens(const mtmd_input_chunk * chunk) { return 0; }
MTMD_API const char * mtmd_input_chunk_get_id(const mtmd_input_chunk * chunk) { return nullptr; }
MTMD_API llama_pos mtmd_input_chunk_get_n_pos(const mtmd_input_chunk * chunk) { return 0; }
MTMD_API mtmd_input_chunk * mtmd_input_chunk_copy(const mtmd_input_chunk * chunk) { return nullptr; }
MTMD_API void mtmd_input_chunk_free(mtmd_input_chunk * chunk) {}
MTMD_API mtmd_input_chunk * mtmd_input_chunk_get_placeholder(const mtmd_input_chunk * chunk) { return nullptr; }
MTMD_API int32_t mtmd_input_chunk_save(const mtmd_input_chunk * chunk, char * out_buf, size_t out_len, size_t * expected_out_len) { return 0; }
MTMD_API mtmd_input_chunk * mtmd_input_chunk_load(const char * buf, size_t len) { return nullptr; }
MTMD_API size_t mtmd_image_tokens_get_n_tokens(const mtmd_image_tokens * image_tokens) { return 0; }
MTMD_API const char * mtmd_image_tokens_get_id(const mtmd_image_tokens * image_tokens) { return nullptr; }
MTMD_API llama_pos mtmd_image_tokens_get_n_pos(const mtmd_image_tokens * image_tokens) { return 0; }
MTMD_API size_t mtmd_image_tokens_get_nx(const mtmd_image_tokens * image_tokens) { return 0; }
MTMD_API size_t mtmd_image_tokens_get_ny(const mtmd_image_tokens * image_tokens) { return 0; }
MTMD_API struct mtmd_decoder_pos mtmd_image_tokens_get_decoder_pos(const mtmd_image_tokens * image_tokens, llama_pos pos_0, size_t i) { struct mtmd_decoder_pos r{}; return r; }
MTMD_API int32_t mtmd_tokenize(const mtmd_context * ctx, mtmd_input_chunks * output, const mtmd_input_text * text, const mtmd_bitmap * const * bitmaps, size_t n_bitmaps) { return 0; }
MTMD_API int32_t mtmd_tokenize_from_parts(const mtmd_context * ctx, mtmd_input_chunks * output, const mtmd_input_part * const * parts, size_t n_parts, bool add_special) { return 0; }
MTMD_API int32_t mtmd_encode(mtmd_context * ctx, const mtmd_image_tokens * image_tokens) { return 0; }
MTMD_API int32_t mtmd_encode_chunk(mtmd_context * ctx, const mtmd_input_chunk * chunk) { return 0; }
MTMD_API float * mtmd_get_output_embd(mtmd_context * ctx) { return nullptr; }
MTMD_API mtmd_batch * mtmd_batch_init(mtmd_context * ctx) { return nullptr; }
MTMD_API void mtmd_batch_free(mtmd_batch * batch) {}
MTMD_API int32_t mtmd_batch_add_chunk(mtmd_batch * batch, const mtmd_input_chunk * chunk) { return 0; }
MTMD_API int32_t mtmd_batch_encode(mtmd_batch * batch) { return 0; }
MTMD_API float * mtmd_batch_get_output_embd(mtmd_batch * batch, const mtmd_input_chunk * chunk) { return nullptr; }
MTMD_API void mtmd_log_set(ggml_log_callback log_callback, void * user_data) {}
MTMD_API struct mtmd_caps mtmd_get_cap_from_file(const char * mmproj_fname) { struct mtmd_caps r{}; return r; }
MTMD_API bool mtmd_support_audio_stream(const mtmd_context * ctx) { return false; }
MTMD_API struct mtmd_audio_stream_params mtmd_audio_stream_params_default(void) { struct mtmd_audio_stream_params r{}; return r; }
MTMD_API mtmd_audio_stream * mtmd_audio_stream_init(mtmd_context * ctx, struct mtmd_audio_stream_params params) { return nullptr; }
MTMD_API void mtmd_audio_stream_free(mtmd_audio_stream * stream) {}
MTMD_API int32_t mtmd_audio_stream_push(mtmd_audio_stream * stream, const float * samples, size_t n_samples) { return 0; }
MTMD_API int32_t mtmd_audio_stream_flush(mtmd_audio_stream * stream, bool end) { return 0; }
MTMD_API int32_t mtmd_audio_stream_step(mtmd_audio_stream * stream, llama_token last_token) { return 0; }
MTMD_API const float * mtmd_audio_stream_get_output_embd(const mtmd_audio_stream * stream) { return nullptr; }
MTMD_API bool mtmd_audio_stream_is_seq_start(const mtmd_audio_stream * stream) { return false; }
MTMD_API int64_t mtmd_audio_stream_get_n_rows(const mtmd_audio_stream * stream) { return 0; }
MTMD_API int64_t mtmd_audio_stream_get_n_rows_flushed(const mtmd_audio_stream * stream) { return 0; }
MTMD_API struct mtmd_gen_audio_info mtmd_gen_audio_get_info(const mtmd_context * ctx) { struct mtmd_gen_audio_info r{}; return r; }
MTMD_API size_t mtmd_gen_audio_read_tensor(mtmd_context * ctx, const char * name, float * out, size_t n_max) { return 0; }
MTMD_API const char * mtmd_gen_audio_voice_name(const mtmd_context * ctx, int32_t idx) { return nullptr; }
MTMD_API int32_t mtmd_gen_audio_g2p(const mtmd_context * ctx, const char * word, char * buf, size_t buf_size) { return 0; }
MTMD_API mtmd_bitmap * mtmd_gen_audio_get_voice(const mtmd_context * ctx, const char * name) { return nullptr; }
MTMD_API struct mtmd_gen_state_params mtmd_gen_state_params_default(void) { struct mtmd_gen_state_params r{}; return r; }
MTMD_API mtmd_gen_state * mtmd_gen_state_init(mtmd_context * ctx, struct mtmd_gen_state_params params) { return nullptr; }
MTMD_API void mtmd_gen_state_free(mtmd_gen_state * state) {}
MTMD_API void mtmd_gen_state_reset(mtmd_gen_state * state) {}
MTMD_API int32_t mtmd_gen_state_set_ref(mtmd_context * ctx, mtmd_gen_state * state) { return 0; }
MTMD_API const int32_t * mtmd_gen_state_get_ref_codes(const mtmd_gen_state * state, size_t * n_codes) { return nullptr; }
MTMD_API struct mtmd_gen_inp mtmd_gen_inp_default(const mtmd_context * ctx) { struct mtmd_gen_inp r{}; return r; }
MTMD_API int32_t mtmd_gen_audio_process(mtmd_context * ctx, mtmd_gen_state * state, const struct mtmd_gen_inp * inp, struct mtmd_gen_out * out) { return 0; }
MTMD_API mtmd_input_chunks * mtmd_test_create_input_chunks(void) { return nullptr; }
MTMD_API struct mtmd_memory_usage mtmd_get_memory_usage(const char * mmproj_fname, struct mtmd_context_params ctx_params) { struct mtmd_memory_usage r{}; return r; }
MTMD_API struct mtmd_helper_video_init_params mtmd_helper_video_init_params_default(void) { struct mtmd_helper_video_init_params r{}; return r; }
MTMD_API struct mtmd_helper_init_opt mtmd_helper_init_opt_default(void) { struct mtmd_helper_init_opt r{}; return r; }
MTMD_API void mtmd_helper_log_set(ggml_log_callback log_callback, void * user_data) {}
MTMD_API struct mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_from_file(const mtmd_context * ctx, const char * fname, bool placeholder, struct mtmd_helper_init_opt opt) { struct mtmd_helper_bitmap_wrapper r{}; return r; }
MTMD_API struct mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_from_buf(const mtmd_context * ctx, const unsigned char * buf, size_t len, bool placeholder, struct mtmd_helper_init_opt opt) { struct mtmd_helper_bitmap_wrapper r{}; return r; }
MTMD_API int32_t mtmd_helper_get_media_meta(const unsigned char * buf, size_t len, struct mtmd_helper_init_opt opt, struct mtmd_helper_media_meta * out) { return 0; }
MTMD_API mtmd_helper_resampler * mtmd_helper_resampler_init(int32_t rate_in, int32_t rate_out) { return nullptr; }
MTMD_API void mtmd_helper_resampler_free(mtmd_helper_resampler * ctx) {}
MTMD_API int64_t mtmd_helper_resampler_process(mtmd_helper_resampler * ctx, const float * in, size_t n_in, const float ** out) { return 0; }
MTMD_API size_t mtmd_helper_get_n_tokens(const mtmd_input_chunks * chunks) { return 0; }
MTMD_API llama_pos mtmd_helper_get_n_pos(const mtmd_input_chunks * chunks) { return 0; }
MTMD_API void mtmd_helper_image_get_decoder_pos(const mtmd_image_tokens * image, llama_pos pos_0, struct mtmd_decoder_pos * out_pos) {}
MTMD_API int32_t mtmd_helper_eval_chunks(mtmd_context * ctx, struct llama_context * lctx, const mtmd_input_chunks * chunks, llama_pos n_past, llama_seq_id seq_id, int32_t n_batch, bool logits_last, llama_pos * new_n_past) { return 0; }
MTMD_API int32_t mtmd_helper_eval_chunk_single(mtmd_context * ctx, struct llama_context * lctx, const mtmd_input_chunk * chunk, llama_pos n_past, llama_seq_id seq_id, int32_t n_batch, bool logits_last, llama_pos * new_n_past) { return 0; }
MTMD_API int32_t mtmd_helper_decode_image_chunk(mtmd_context * ctx, struct llama_context * lctx, const mtmd_input_chunk * chunk, float * encoded_embd, llama_pos n_past, llama_seq_id seq_id, int32_t n_batch, llama_pos * new_n_past, mtmd_helper_post_decode_callback callback, void * user_data) { return 0; }
MTMD_API mtmd_helper_video * mtmd_helper_video_init(const struct mtmd_context * mctx, const char * path, struct mtmd_helper_video_init_params params) { return nullptr; }
MTMD_API mtmd_helper_video * mtmd_helper_video_init_from_buf(const struct mtmd_context * mctx, const unsigned char * buf, size_t len, struct mtmd_helper_video_init_params params) { return nullptr; }
MTMD_API void mtmd_helper_video_free(mtmd_helper_video * ctx) {}
MTMD_API struct mtmd_helper_video_info mtmd_helper_video_get_info(const mtmd_helper_video * ctx) { struct mtmd_helper_video_info r{}; return r; }
MTMD_API int32_t mtmd_helper_video_read_next(mtmd_helper_video * ctx, mtmd_bitmap ** out_bitmap, char ** out_text) { return 0; }
MTMD_API struct mtmd_helper_cap mtmd_helper_get_capabilities(const struct llama_model * model, const struct mtmd_context * mctx) { struct mtmd_helper_cap r{}; r.chat = true; r.text_gen = true; return r; }
MTMD_API bool mtmd_helper_model_can_chat(const struct llama_context * lctx, const struct mtmd_context * mctx) { return false; }
MTMD_API bool mtmd_helper_support_video(const struct mtmd_context * ctx) { return false; }
MTMD_API struct mtmd_helper_gen_audio_inp mtmd_helper_gen_audio_inp_default(void) { struct mtmd_helper_gen_audio_inp r{}; return r; }
MTMD_API mtmd_helper_gen_audio * mtmd_helper_gen_audio_init(struct llama_context * lctx, struct mtmd_context * mctx) { return nullptr; }
MTMD_API void mtmd_helper_gen_audio_free(mtmd_helper_gen_audio * ctx) {}
MTMD_API void mtmd_helper_gen_audio_reset(mtmd_helper_gen_audio * ctx) {}
MTMD_API int32_t mtmd_helper_gen_audio_max_frames(const mtmd_helper_gen_audio * ctx) { return 0; }
MTMD_API int32_t mtmd_helper_gen_audio_set_input(mtmd_helper_gen_audio * ctx, const struct mtmd_helper_gen_audio_inp * inp) { return 0; }
MTMD_API int32_t mtmd_helper_gen_audio_step_prompt(mtmd_helper_gen_audio * ctx, int32_t n_batch) { return 0; }
MTMD_API int32_t mtmd_helper_gen_audio_step_gen(mtmd_helper_gen_audio * ctx, llama_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop) { return 0; }
MTMD_API bool mtmd_helper_gen_audio_next_is_text(mtmd_helper_gen_audio * ctx) { return false; }
MTMD_API const llama_logit_bias * mtmd_helper_gen_audio_get_logit_bias(mtmd_helper_gen_audio * ctx, size_t * n_bias) { return nullptr; }
MTMD_API int32_t mtmd_helper_audio_stream_get_logit_bias(const mtmd_context * mctx, const struct llama_model * model, llama_logit_bias * out, int32_t n_max) { return 0; }
MTMD_API int32_t mtmd_helper_gen_audio_get_output(mtmd_helper_gen_audio * ctx, int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) { return 0; }
MTMD_API int32_t mtmd_helper_gen_audio_flush(mtmd_helper_gen_audio * ctx) { return 0; }
