/* SPDX-License-Identifier: MIT */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <spa/buffer/buffer.h>
#include <spa/buffer/meta.h>
#include <spa/param/format.h>
#include <spa/param/ndarray.h>
#include <spa/pod/builder.h>
#include <spa/utils/result.h>

#include <pipewire/pipewire.h>

#define MASK_ELEMENTS 4u
#ifndef RECONSTRUCTOR_ROWS
#define RECONSTRUCTOR_ROWS 221u
#endif
#ifndef RECONSTRUCTOR_COLUMNS
#define RECONSTRUCTOR_COLUMNS 3600u
#endif
#ifndef RECONSTRUCTOR_DIMENSIONS
#define RECONSTRUCTOR_DIMENSIONS 2u
#endif
#ifndef RECONSTRUCTOR_SCHEMA
#define RECONSTRUCTOR_SCHEMA "pipewireao/pwfs-reconstructor-f32/1"
#endif
#ifndef RECONSTRUCTOR_SOURCE_NAME
#define RECONSTRUCTOR_SOURCE_NAME "julia-reconstructor-source"
#endif
#ifndef RECONSTRUCTOR_STREAM_NAME
#define RECONSTRUCTOR_STREAM_NAME "reconstructor"
#endif
#define RECONSTRUCTOR_ELEMENTS (RECONSTRUCTOR_ROWS * RECONSTRUCTOR_COLUMNS)
#ifdef RECONSTRUCTOR_ROW_MAJOR
#define RECONSTRUCTOR_LAYOUT SPA_NDARRAY_LAYOUT_ROW_MAJOR
#else
#define RECONSTRUCTOR_LAYOUT SPA_NDARRAY_LAYOUT_COLUMN_MAJOR
#endif

enum source_request {
	SOURCE_REQUEST_NONE,
	SOURCE_REQUEST_PUBLISH,
	SOURCE_REQUEST_ACKNOWLEDGE,
};

struct parameter_source {
	struct pw_main_loop *loop;
	struct pw_context *context;
	struct pw_core *core;
	struct pw_stream *source;
	struct spa_hook source_listener;
	struct spa_source *control;
	struct spa_source *timeout_timer;
	struct pw_buffer *published_buffer;
	atomic_int source_state;
	atomic_int request;
	atomic_bool produced;
	atomic_bool returned;
	atomic_int result;
	bool reconstructor;
};

static void quit_with_error(struct parameter_source *data, const char *message)
{
	int expected = 0;

	if (atomic_compare_exchange_strong_explicit(&data->result, &expected, 1,
			memory_order_acq_rel, memory_order_relaxed))
		pw_log_error("%s", message);
	pw_main_loop_quit(data->loop);
}

static void source_state_changed(void *userdata, enum pw_stream_state old,
		enum pw_stream_state state, const char *error)
{
	struct parameter_source *data = userdata;

	(void)old;
	atomic_store_explicit(&data->source_state, state, memory_order_release);
	if (state == PW_STREAM_STATE_ERROR) {
		pw_log_error("Parameter source stream error: %s",
			error == NULL ? "unknown" : error);
		quit_with_error(data, "Parameter source entered the error state");
	} else if (state == PW_STREAM_STATE_STREAMING) {
		printf("STREAMING\n");
		fflush(stdout);
	}
}

static bool valid_buffer(const struct pw_buffer *buffer)
{
	const struct spa_data *block;

	if (buffer == NULL || buffer->buffer == NULL ||
	    buffer->buffer->n_datas != 1)
		return false;
	block = &buffer->buffer->datas[0];
	return block->data != NULL && block->chunk != NULL &&
		block->maxsize >= MASK_ELEMENTS;
}

static void queue_absent_parameter(struct parameter_source *data,
		struct pw_buffer *buffer)
{
	struct spa_data *block;

	if (!valid_buffer(buffer)) {
		(void)pw_stream_return_buffer(data->source, buffer);
		quit_with_error(data, "Parameter source received an invalid absent buffer");
		return;
	}
	block = &buffer->buffer->datas[0];
	block->chunk->offset = 0;
	block->chunk->size = 0;
	block->chunk->stride = 1;
	block->chunk->flags = 0;
	(void)pw_stream_queue_buffer(data->source, buffer);
}

static void publish_parameter(struct parameter_source *data, struct pw_buffer *buffer)
{
	static const uint8_t replacement[MASK_ELEMENTS] = { 0u, 1u, 1u, 1u };
	struct spa_data *block = &buffer->buffer->datas[0];
	struct spa_meta_header *header;

	if (atomic_load_explicit(&data->produced, memory_order_acquire) ||
	    !valid_buffer(buffer)) {
		(void)pw_stream_queue_buffer(data->source, buffer);
		quit_with_error(data, "Parameter source received an invalid publish buffer");
		return;
	}
	if (data->reconstructor) {
		quit_with_error(data, "silent reconstructor follower cannot publish");
		return;
	}
	if (block->maxsize < sizeof(replacement)) {
		(void)pw_stream_queue_buffer(data->source, buffer);
		quit_with_error(data, "Parameter source buffer is too small");
		return;
	}
	memcpy(block->data, replacement, sizeof(replacement));
	block->chunk->offset = 0;
	block->chunk->size = sizeof(replacement);
	block->chunk->stride = sizeof(replacement[0]);
	block->chunk->flags = 0;
	header = spa_buffer_find_meta_data(buffer->buffer, SPA_META_Header,
			sizeof(*header));
	if (header == NULL) {
		(void)pw_stream_queue_buffer(data->source, buffer);
		quit_with_error(data, "Parameter source Header metadata is unavailable");
		return;
	}
	*header = (struct spa_meta_header) { .seq = 1u };
	data->published_buffer = buffer;
	atomic_store_explicit(&data->produced, true, memory_order_release);
	atomic_store_explicit(&data->request, SOURCE_REQUEST_NONE,
			memory_order_release);
	(void)pw_stream_queue_buffer(data->source, buffer);
	printf("PARAMETER SOURCE pupil-mask=0,1,1,1\n");
	fflush(stdout);
}

static void acknowledge_parameter(struct parameter_source *data,
		struct pw_buffer *buffer)
{
	if (buffer != data->published_buffer) {
		queue_absent_parameter(data, buffer);
		return;
	}
	atomic_store_explicit(&data->request, SOURCE_REQUEST_NONE,
			memory_order_release);
	if (pw_stream_return_buffer(data->source, buffer) < 0) {
		quit_with_error(data, "could not return the Parameter source buffer");
		return;
	}
	atomic_store_explicit(&data->returned, true, memory_order_release);
	printf("PARAMETER RETURNED\n");
	fflush(stdout);
}

static void source_process(void *userdata)
{
	struct parameter_source *data = userdata;
	struct pw_buffer *buffer;
	int request;

	buffer = pw_stream_dequeue_buffer(data->source);
	if (buffer == NULL)
		return;
	request = atomic_load_explicit(&data->request, memory_order_acquire);
	if (request == SOURCE_REQUEST_NONE)
		queue_absent_parameter(data, buffer);
	else if (request == SOURCE_REQUEST_PUBLISH)
		publish_parameter(data, buffer);
	else if (request == SOURCE_REQUEST_ACKNOWLEDGE)
		acknowledge_parameter(data, buffer);
	else {
		(void)pw_stream_queue_buffer(data->source, buffer);
		quit_with_error(data, "Parameter source received an unknown request");
	}
}

static const struct pw_stream_events source_events = {
	PW_VERSION_STREAM_EVENTS,
	.state_changed = source_state_changed,
	.process = source_process,
};

static bool trigger_process(struct parameter_source *data, enum source_request request)
{
	if (atomic_load_explicit(&data->source_state, memory_order_acquire) !=
			PW_STREAM_STATE_STREAMING)
		return false;
	atomic_store_explicit(&data->request, request, memory_order_release);
	return pw_stream_trigger_process(data->source) >= 0;
}

static void trigger_source(void *userdata, int fd, uint32_t mask)
{
	struct parameter_source *data = userdata;
	uint8_t command;

	if ((mask & SPA_IO_IN) == 0 || read(fd, &command, sizeof(command)) !=
			(ssize_t)sizeof(command)) {
		quit_with_error(data, "could not read Parameter source trigger");
		return;
	}
	if (data->reconstructor) {
		if (command == 'q')
			pw_main_loop_quit(data->loop);
		else
			quit_with_error(data,
				"silent reconstructor follower received an unknown command");
		return;
	}
	if (command == 'p') {
		if (atomic_load_explicit(&data->produced, memory_order_acquire) ||
		    !trigger_process(data, SOURCE_REQUEST_PUBLISH))
			quit_with_error(data, "could not publish the Parameter replacement");
		return;
	}
	if (command == 'a') {
		if (!atomic_load_explicit(&data->produced, memory_order_acquire)) {
			quit_with_error(data, "Parameter acknowledgement preceded publication");
			return;
		}
		if (!atomic_load_explicit(&data->returned, memory_order_acquire) &&
		    !trigger_process(data, SOURCE_REQUEST_ACKNOWLEDGE))
			quit_with_error(data, "could not check the Parameter buffer lease");
		return;
	}
	if (command == 'q') {
		if (!atomic_load_explicit(&data->produced, memory_order_acquire) ||
		    !atomic_load_explicit(&data->returned, memory_order_acquire))
			quit_with_error(data, "Parameter source stopped before handoff completed");
		else
			pw_main_loop_quit(data->loop);
		return;
	}
	quit_with_error(data, "Parameter source received an unknown command");
}

static void stop(void *userdata, int signal_number)
{
	struct parameter_source *data = userdata;

	(void)signal_number;
	if (!data->reconstructor &&
	    (!atomic_load_explicit(&data->produced, memory_order_acquire) ||
	     !atomic_load_explicit(&data->returned, memory_order_acquire)))
		quit_with_error(data, "Parameter source interrupted before handoff completed");
	else
		pw_main_loop_quit(data->loop);
}

static void timeout(void *userdata, uint64_t expirations)
{
	struct parameter_source *data = userdata;

	(void)expirations;
	quit_with_error(data, "Parameter source timed out");
}

static struct spa_pod *build_format(struct spa_pod_builder *builder,
		bool reconstructor)
{
	static const uint32_t mask_shape[] = { 2u, 2u };
	static const uint32_t reconstructor_shape[] = {
		RECONSTRUCTOR_ROWS, RECONSTRUCTOR_COLUMNS
	};
	const uint32_t *shape = reconstructor ? reconstructor_shape : mask_shape;
	uint32_t dimensions = reconstructor ? RECONSTRUCTOR_DIMENSIONS : 2u;
	struct spa_pod_frame object;

	spa_pod_builder_push_object(builder, &object, SPA_TYPE_OBJECT_Format,
			SPA_PARAM_EnumFormat);
	spa_pod_builder_add(builder,
			SPA_FORMAT_mediaType,
			SPA_POD_Id(SPA_MEDIA_TYPE_application),
			SPA_FORMAT_mediaSubtype,
			SPA_POD_Id(SPA_MEDIA_SUBTYPE_ndarray),
			SPA_FORMAT_NDARRAY_elementType,
			SPA_POD_Id(reconstructor ? SPA_ELEMENT_TYPE_F32_LE :
				SPA_ELEMENT_TYPE_BOOL8),
			SPA_FORMAT_NDARRAY_shape,
			SPA_POD_Array(sizeof(uint32_t), SPA_TYPE_Int,
				dimensions, shape),
			SPA_FORMAT_NDARRAY_layout,
			SPA_POD_Id(RECONSTRUCTOR_LAYOUT),
			SPA_FORMAT_NDARRAY_schema,
			SPA_POD_String(reconstructor ?
				RECONSTRUCTOR_SCHEMA :
				"pipewireao/pyramid-pupil-mask-bool/1"), 0);
	return spa_pod_builder_pop(builder, &object);
}

static struct spa_pod *build_header_meta(struct spa_pod_builder *builder)
{
	return spa_pod_builder_add_object(builder,
			SPA_TYPE_OBJECT_ParamMeta, SPA_PARAM_Meta,
			SPA_PARAM_META_type, SPA_POD_Id(SPA_META_Header),
			SPA_PARAM_META_size,
			SPA_POD_Int(sizeof(struct spa_meta_header)));
}

int main(int argc, char *argv[])
{
	static const char data_loops[] =
		"[ { loop.name=julia-mask-source loop.class=data.rt "
		"loop.idle=eventfd } ]";
	struct parameter_source data = { 0 };
	struct pw_properties *context_properties, *source_properties;
	struct spa_pod_builder builder;
	struct spa_pod *params[2];
	struct timespec timeout_value = { .tv_sec = 30 };
	uint8_t pods[1024];
	int result;
	bool reconstructor = argc == 2 && strcmp(argv[1], "--reconstructor") == 0;

	if (argc > 1 && !reconstructor) {
		fprintf(stderr, "usage: %s [--reconstructor]\n", argv[0]);
		return 2;
	}

	pw_init(&argc, &argv);
	atomic_init(&data.source_state, PW_STREAM_STATE_UNCONNECTED);
	atomic_init(&data.request, SOURCE_REQUEST_NONE);
	atomic_init(&data.produced, false);
	atomic_init(&data.returned, false);
	atomic_init(&data.result, 0);
	data.reconstructor = reconstructor;
	data.loop = pw_main_loop_new(NULL);
	if (data.loop == NULL) {
		pw_log_error("could not create main loop: %s", strerror(errno));
		atomic_store(&data.result, 1);
		goto done;
	}
	context_properties = pw_properties_new("context.data-loops", data_loops,
			NULL);
	data.context = pw_context_new(pw_main_loop_get_loop(data.loop),
			context_properties, 0);
	if (data.context == NULL) {
		pw_log_error("could not create context: %s", strerror(errno));
		atomic_store(&data.result, 1);
		goto done;
	}
	data.core = pw_context_connect(data.context, NULL, 0);
	if (data.core == NULL) {
		pw_log_error("could not connect core: %s", strerror(errno));
		atomic_store(&data.result, 1);
		goto done;
	}
	source_properties = pw_properties_new(PW_KEY_NODE_NAME,
			reconstructor ? RECONSTRUCTOR_SOURCE_NAME : "julia-mask-source",
			PW_KEY_NODE_LOOP_NAME,
			"julia-mask-source", PW_KEY_MEDIA_TYPE, "Application",
			PW_KEY_MEDIA_CATEGORY, "Playback", PW_KEY_MEDIA_ROLE, "Test",
			NULL);
	data.source = pw_stream_new(data.core,
			reconstructor ? RECONSTRUCTOR_STREAM_NAME : "pupil-mask", source_properties);
	if (data.source == NULL) {
		pw_log_error("could not create Parameter stream: %s",
				strerror(errno));
		atomic_store(&data.result, 1);
		goto done;
	}
	pw_stream_add_listener(data.source, &data.source_listener,
			&source_events, &data);
	spa_pod_builder_init(&builder, pods, sizeof(pods));
	params[0] = build_format(&builder, reconstructor);
	params[1] = build_header_meta(&builder);
	if (params[0] == NULL || params[1] == NULL) {
		pw_log_error("could not build Parameter stream parameters");
		atomic_store(&data.result, 1);
		goto done;
	}
	/* The row source remains the sole driver. This follower requests a
	 * control-only graph cycle when a sparse replacement is ready. */
	result = pw_stream_connect(data.source, PW_DIRECTION_OUTPUT, PW_ID_ANY,
			PW_STREAM_FLAG_MAP_BUFFERS |
			PW_STREAM_FLAG_RT_PROCESS | PW_STREAM_FLAG_NO_CONVERT,
			(const struct spa_pod **)params, SPA_N_ELEMENTS(params));
	if (result < 0) {
		pw_log_error("could not connect Parameter source: %s",
				spa_strerror(result));
		atomic_store(&data.result, 1);
		goto done;
	}
	data.timeout_timer = pw_loop_add_timer(pw_main_loop_get_loop(data.loop),
			timeout, &data);
	if (data.timeout_timer == NULL) {
		pw_log_error("could not create timeout timer: %s", strerror(errno));
		atomic_store(&data.result, 1);
		goto done;
	}
	if (!reconstructor)
		pw_loop_update_timer(pw_main_loop_get_loop(data.loop), data.timeout_timer,
				&timeout_value, NULL, false);
	data.control = pw_loop_add_io(pw_main_loop_get_loop(data.loop), STDIN_FILENO,
			SPA_IO_IN | SPA_IO_HUP | SPA_IO_ERR, false, trigger_source, &data);
	if (data.control == NULL) {
		pw_log_error("could not create source control: %s", strerror(errno));
		atomic_store(&data.result, 1);
		goto done;
	}
	pw_loop_add_signal(pw_main_loop_get_loop(data.loop), SIGINT, stop, &data);
	pw_loop_add_signal(pw_main_loop_get_loop(data.loop), SIGTERM, stop, &data);
	printf("CONNECT_ACCEPTED\n");
	fflush(stdout);
	pw_main_loop_run(data.loop);
	if (!data.reconstructor &&
	    atomic_load_explicit(&data.result, memory_order_relaxed) == 0 &&
	    (!atomic_load_explicit(&data.produced, memory_order_acquire) ||
	     !atomic_load_explicit(&data.returned, memory_order_acquire))) {
		pw_log_error("incomplete connected Parameter handoff");
		atomic_store(&data.result, 1);
	}
	if (atomic_load_explicit(&data.result, memory_order_relaxed) == 0) {
		printf("RESULT produced=%u returned=%u\n",
			data.reconstructor ? 0u : 1u, data.reconstructor ? 0u : 1u);
		fflush(stdout);
	}

done:
	if (data.source != NULL)
		pw_stream_destroy(data.source);
	if (data.core != NULL)
		pw_core_disconnect(data.core);
	if (data.context != NULL)
		pw_context_destroy(data.context);
	if (data.loop != NULL)
		pw_main_loop_destroy(data.loop);
	pw_deinit();
	return atomic_load_explicit(&data.result, memory_order_relaxed);
}
