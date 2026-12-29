/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <errno.h>
#include <sys/wait.h>
#include <pipewire/pipewire.h>

static struct pw_buffer *test_dequeue(struct pw_stream *stream);
static int test_queue(struct pw_stream *stream, struct pw_buffer *buffer);
static int test_time(struct pw_stream *stream, struct pw_time *time, size_t size);
static int test_trigger(struct pw_stream *stream);
static int test_signal(struct pw_loop *loop, struct spa_source *source);
static int test_timer(struct pw_loop *loop, struct spa_source *source,
		struct timespec *value, struct timespec *interval, bool absolute);
static void test_quit(struct pw_main_loop *loop);
#define pw_stream_dequeue_buffer test_dequeue
#define pw_stream_queue_buffer test_queue
#define pw_stream_get_time_n test_time
#define pw_stream_trigger_process test_trigger
#define pw_loop_signal_event test_signal
#define pw_loop_update_timer test_timer
#define pw_main_loop_quit test_quit
#define main rtc_benchmark_main
#include "scripts/julia_progressive_rtc_latency_client.c"
#undef main

static struct rtc_client *active;
static struct pw_buffer loan;
static struct spa_buffer buffer;
static struct spa_data block;
static struct spa_chunk chunk;
static struct spa_meta meta;
static struct spa_meta_header header;
static float pixels[ROW_BLOCK_ELEMENTS];
static bool available, publish_on_trigger;
static int dequeue_error, trigger_result;
static unsigned borrowed, queued, attempts, signals, disarms, quits;

static struct pw_buffer *test_dequeue(struct pw_stream *stream SPA_UNUSED)
{
	attempts++;
	if (!available) {
		errno = dequeue_error;
		return NULL;
	}
	available = false;
	borrowed++;
	return &loan;
}

static int test_queue(struct pw_stream *stream SPA_UNUSED, struct pw_buffer *value)
{
	assert(value == &loan);
	queued++;
	return 0;
}

static int test_time(struct pw_stream *stream SPA_UNUSED,
		struct pw_time *time, size_t size)
{
	assert(size == sizeof(*time));
	time->avail_buffers = 30;
	return 0;
}

static int test_trigger(struct pw_stream *stream SPA_UNUSED)
{
	if (publish_on_trigger)
		source_process(active);
	return trigger_result;
}

static int test_signal(struct pw_loop *loop SPA_UNUSED,
		struct spa_source *source SPA_UNUSED)
{
	signals++;
	return 0;
}

static int test_timer(struct pw_loop *loop SPA_UNUSED,
		struct spa_source *source SPA_UNUSED, struct timespec *value,
		struct timespec *interval, bool absolute SPA_UNUSED)
{
	assert(value->tv_sec == 0 && value->tv_nsec == 0);
	assert(interval->tv_sec == 0 && interval->tv_nsec == 0);
	disarms++;
	return 0;
}

static void test_quit(struct pw_main_loop *loop SPA_UNUSED)
{
	quits++;
}

static struct rtc_client fixture(uint32_t frames)
{
	struct rtc_client data = { 0 };
	data.total_frames = frames;
	data.total_blocks = frames * BLOCKS_PER_FRAME;
	data.block_interval_ns = 1000;
	data.first_deadline_ns = monotonic_ns() - 1000;
	data.retry_event = (struct spa_source *)(uintptr_t)1; /* Opaque fake event token. */
	data.arrivals = calloc(data.total_blocks, sizeof(*data.arrivals));
	data.frames = calloc(frames, sizeof(*data.frames));
	assert(data.arrivals != NULL && data.frames != NULL);
	for (uint32_t index = 0; index < data.total_blocks; index++) {
		atomic_init(&data.arrivals[index].state, ARRIVAL_EMPTY);
		atomic_init(&data.arrivals[index].publication_ns, 0);
		atomic_init(&data.arrivals[index].trigger_result, INT_MIN);
		atomic_init(&data.arrivals[index].state_after_trigger, ARRIVAL_EMPTY);
		atomic_init(&data.arrivals[index].publications_in_trigger, 0);
		atomic_init(&data.arrivals[index].dequeue_errno, 0);
		atomic_init(&data.arrivals[index].available_at_failure, 0);
	}
	for (uint32_t frame = 0; frame < frames; frame++)
		atomic_init(&data.frames[frame].command_receipt_ns, 0);
	block = (struct spa_data) { .data = pixels, .maxsize = sizeof(pixels), .chunk = &chunk };
	meta = (struct spa_meta) { .type = SPA_META_Header, .size = sizeof(header), .data = &header };
	buffer = (struct spa_buffer) { .n_datas = 1, .datas = &block, .n_metas = 1, .metas = &meta };
	loan = (struct pw_buffer) { .buffer = &buffer };
	available = publish_on_trigger = false;
	dequeue_error = EAGAIN;
	trigger_result = 0;
	borrowed = queued = attempts = signals = disarms = quits = 0;
	return data;
}

static void clear_fixture(struct rtc_client *data)
{
	free(data->arrivals);
	free(data->frames);
	active = NULL;
}

static void capacity_and_recovery(void)
{
	struct rtc_client data = fixture(4);
	active = &data;
	for (uint32_t index = 0; index < 3 * BLOCKS_PER_FRAME; index++)
		admit_arrival(&data, index);
	assert(atomic_load(&data.accepted) == SOURCE_PENDING_ROWS);
	assert(data.reserved_rows == SOURCE_PENDING_ROWS && data.pending_rows == SOURCE_PENDING_ROWS);
	assert(data.max_reserved_rows == SOURCE_PENDING_ROWS && data.rejected_source_frames == 1);
	for (uint32_t index = 2 * BLOCKS_PER_FRAME; index < 3 * BLOCKS_PER_FRAME; index++) {
		assert(atomic_load(&data.arrivals[index].state) == ARRIVAL_MISSED);
		assert(data.arrivals[index].nominal_deadline_ns == data.first_deadline_ns + index * data.block_interval_ns);
	}
	for (uint32_t index = 0; index < SOURCE_PENDING_ROWS; index++) {
		available = true;
		source_process(&data);
		assert(header.seq == index / BLOCKS_PER_FRAME + 1);
		assert(header.offset == (index % BLOCKS_PER_FRAME) * ROW_BLOCK_ROWS);
	}
	assert(data.pending_rows == 0 && data.reserved_rows == 0);
	admit_arrival(&data, 3 * BLOCKS_PER_FRAME);
	available = true;
	source_process(&data);
	assert(header.seq == 4 && header.offset == 0);
	assert(atomic_load(&data.produced) == SOURCE_PENDING_ROWS + 1);
	assert(data.rejected_source_frames == 1 && quits == 0);
	clear_fixture(&data);
}

static void unavailable_loan_retains_arrival(void)
{
	struct rtc_client data = fixture(1);
	active = &data;
	admit_arrival(&data, 0);
	source_process(&data);
	assert(atomic_load(&data.arrivals[0].state) == ARRIVAL_PENDING);
	assert(atomic_load(&data.claim_cursor) == 0 && data.pending_rows == 1);
	assert(atomic_load(&data.arrivals[0].dequeue_errno) == EAGAIN);
	assert(atomic_load(&data.arrivals[0].available_at_failure) == 30);
	assert(borrowed == 0 && queued == 0 && data.reserved_rows == BLOCKS_PER_FRAME);
	available = true;
	source_process(&data);
	assert(header.seq == 1 && header.offset == 0 && pixels[0] == 1032.0f);
	assert(header.pts == (int64_t)data.arrivals[0].nominal_deadline_ns);
	assert(atomic_load(&data.arrivals[0].state) == ARRIVAL_PUBLISHED);
	assert(atomic_load(&data.claim_cursor) == 1 && data.pending_rows == 0);
	source_process(&data);
	assert(borrowed == 1 && queued == 1 && attempts == 2 && quits == 0);
	clear_fixture(&data);
}

static void rejected_trigger_can_publish(void)
{
	struct rtc_client data = fixture(1);
	active = &data;
	admit_arrival(&data, 0);
	available = publish_on_trigger = true;
	trigger_result = -EBUSY;
	drive_arrivals(&data, 0);
	assert(atomic_load(&data.arrivals[0].state) == ARRIVAL_PUBLISHED);
	assert(atomic_load(&data.produced) == 1 && atomic_load(&data.trigger_busy) == 1);
	assert(atomic_load(&data.accepted) == 1 && queued == 1 && quits == 0);
	clear_fixture(&data);
}

static void finite_timer_and_completion_wakes(void)
{
	struct rtc_client data = fixture(1);
	active = &data;
	schedule_uniform_arrivals(&data, BLOCKS_PER_FRAME);
	assert(disarms == 1 && atomic_load(&data.scheduled) == BLOCKS_PER_FRAME);
	unsigned triggers = atomic_load(&data.trigger_accepted);
	schedule_uniform_arrivals(&data, 1);
	assert(atomic_load(&data.trigger_accepted) == triggers && disarms == 1);
	available = true;
	source_process(&data);
	source_trigger_done(&data);
	assert(signals == 1);
	source_trigger_done(&data);
	assert(signals == 1); /* A control-only completion cannot perpetuate retries. */
	available = true;
	source_process(&data);
	data.retry_event = NULL; /* Event destroyed before stream callbacks retire. */
	source_trigger_done(&data);
	assert(signals == 1);
	clear_fixture(&data);
}

static void unexpected_failures_stop(void)
{
	struct rtc_client data = fixture(1);
	active = &data;
	admit_arrival(&data, 0);
	dequeue_error = EINVAL;
	source_process(&data);
	assert(atomic_load(&data.result) == 1 && quits == 1 && queued == 0);
	clear_fixture(&data);
	data = fixture(1);
	active = &data;
	trigger_result = -EIO;
	assert(drive_source(&data) == -EIO);
	assert(atomic_load(&data.trigger_failures) == 1 && quits == 1);
	clear_fixture(&data);
}

static void finite_phases_and_journal(void)
{
	struct rtc_client data = { 0 };
	char *args[] = { "test", "--frame-rate", "500", "--warmup-frames", "1",
		"--sample-frames", "5", "--overload-frame-rate", "2000", "--overload-frames", "2",
		"--readout-us", "500", "--csv", "/tmp/not-written" };
	parse_arguments(&data, SPA_N_ELEMENTS(args), args);
	struct rtc_client allocated = fixture(data.total_frames);
	data.arrivals = allocated.arrivals;
	data.frames = allocated.frames;
	data.first_deadline_ns = UINT64_C(1000000000);
	assert(nominal_block_deadline_ns(&data, 2 * BLOCKS_PER_FRAME) == UINT64_C(1004000000));
	assert(nominal_block_deadline_ns(&data, 4 * BLOCKS_PER_FRAME) == UINT64_C(1005000000));
	assert(nominal_block_deadline_ns(&data, 5 * BLOCKS_PER_FRAME) == UINT64_C(1007000000));
	assert(strcmp(frame_phase(&data, 2), "overload") == 0);
	assert(strcmp(frame_phase(&data, 4), "recovery") == 0);
	for (uint32_t i = 1; i < data.total_blocks; i++)
		assert(nominal_block_deadline_ns(&data, i) > nominal_block_deadline_ns(&data, i-1));
	active = &data;
	for (uint32_t i = 0; i < data.total_blocks; i++) {
		admit_arrival(&data, i);
		available = true;
		source_process(&data);
		assert(header.seq == i / BLOCKS_PER_FRAME + 1);
		assert(header.offset == (i % BLOCKS_PER_FRAME) * ROW_BLOCK_ROWS);
		assert(header.pts == (int64_t)nominal_block_deadline_ns(&data, i));
		assert(((header.flags & SPA_META_HEADER_FLAG_MARKER) != 0) ==
			(i % BLOCKS_PER_FRAME == BLOCKS_PER_FRAME - 1));
	}
	assert(data.rejected_source_frames == 0 && data.reserved_rows == 0 && data.pending_rows == 0);
	clear_fixture(&data);
	/* The cold journal contains every original descriptor, including beyond
	 * the older 4096-row diagnostic cap; serialization does not mutate state. */
	data = fixture(4096 / BLOCKS_PER_FRAME + 1);
	for (uint32_t i = 0; i < data.total_blocks; i++)
		admit_arrival(&data, i);
	char path[] = "/tmp/rtc-source-journal-XXXXXX";
	int fd = mkstemp(path);
	assert(fd >= 0 && close(fd) == 0);
	data.arrival_csv_path = path;
	uint32_t pending = data.pending_rows, reserved = data.reserved_rows;
	assert(write_arrival_journal(&data) == 0);
	assert(data.pending_rows == pending && data.reserved_rows == reserved);
	FILE *input = fopen(path, "r");
	assert(input != NULL);
	char line[512]; uint32_t lines = 0;
	while (fgets(line, sizeof(line), input) != NULL)
		lines++;
	assert(lines == data.total_blocks + 1);
	assert(fclose(input) == 0 && unlink(path) == 0);
	clear_fixture(&data);
}

static void phase_preparation_rejection(void)
{
	char overflow_sample[32];
	snprintf(overflow_sample, sizeof(overflow_sample), "%u", UINT32_MAX / BLOCKS_PER_FRAME - 100u);
	const char *bad[][12] = {
		{ "test", "--csv", "/tmp/not-written", "--overload-frame-rate", "2000", NULL },
		{ "test", "--csv", "/tmp/not-written", "--sample-frames", "2",
		  "--overload-frame-rate", "2000", "--overload-frames", "2", "--readout-us", "500", NULL },
		{ "test", "--csv", "/tmp/not-written", "--overload-frame-rate", "4000",
		  "--overload-frames", "2", "--readout-us", "500", NULL },
		{ "test", "--csv", "/tmp/not-written", "--sample-frames", "4294967295", NULL },
		{ "test", "--csv", "/tmp/not-written", "--sample-frames", overflow_sample, NULL },
	};
	for (size_t i = 0; i < SPA_N_ELEMENTS(bad); i++) {
		pid_t child = fork();
		assert(child >= 0);
		if (child == 0) {
			struct rtc_client data = { 0 }; int argc = 0;
			while (bad[i][argc] != NULL) argc++;
			parse_arguments(&data, argc, (char **)bad[i]);
			_exit(0);
		}
		int status;
		assert(waitpid(child, &status, 0) == child);
		assert(WIFEXITED(status) && WEXITSTATUS(status) == 2);
	}
}

static void sdk5_buffer_contract(void)
{
	uint8_t storage[512];
	struct spa_pod_builder builder = SPA_POD_BUILDER_INIT(storage, sizeof(storage));
	struct spa_pod *params = build_row_buffers(&builder);
	int32_t count;
	int64_t size, stride;

	assert(params != NULL);
	assert(spa_pod_parse_object(params, SPA_TYPE_OBJECT_ParamBuffers, NULL,
			SPA_PARAM_BUFFERS_buffers, SPA_POD_Int(&count),
			SPA_PARAM_BUFFERS_size, SPA_POD_Long(&size),
			SPA_PARAM_BUFFERS_stride, SPA_POD_Long(&stride)) == 3);
	assert(count == 32 && size == 512 && stride == 8);
}

int main(void)
{
	sdk5_buffer_contract();
	phase_preparation_rejection();
	finite_phases_and_journal();
	capacity_and_recovery();
	unavailable_loan_retains_arrival();
	rejected_trigger_can_publish();
	finite_timer_and_completion_wakes();
	unexpected_failures_stop();
	printf("source arrival contracts passed (rows/block=%u, pending rows=%u)\n",
		ROW_BLOCK_ROWS, SOURCE_PENDING_ROWS);
	return 0;
}
