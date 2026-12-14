struct TestCapturedDevice end

mutable struct TestCapturedContext
    fail_launch::Bool
    fail_synchronize::Bool
    fail_restore::Bool
    fail_pin::Bool
    fail_copy_from_at::Int
    active::Bool
    pending_destinations::Vector{Any}
    pending_sources::Vector{Any}
    pending_count::Int
    closed_copies::Int
    fail_closed_copy_at::Int
end

struct TestCapturedExecutable{C,F,N}
    capture_status::C
    frame_status::F
    nodes::N
end

const TEST_CAPTURE_RECORD_COUNT = Ref(0)

struct TestClearCapturedFrameStatus end

function (::TestClearCapturedFrameStatus)(status; ndrange)
    ndrange == 1 || error("test frame status requires one work item")
    status[1] = Int32(0)
    return nothing
end

FilterGraphs._prepare_captured_context(::TestCapturedDevice) =
    TestCapturedContext(
        false,
        false,
        false,
        false,
        0,
        false,
        Vector{Any}(undef, 8),
        Vector{Any}(undef, 8),
        0,
        0,
        0,
    )

function FilterGraphs._activate_captured_context(context::TestCapturedContext)
    context.active && error("test captured context is already active")
    context.active = true
    return nothing
end

function FilterGraphs._restore_captured_context!(
    context::TestCapturedContext,
    ::Nothing,
)
    context.active || error("test captured context is not active")
    context.active = false
    context.fail_restore && error("injected captured context restoration failure")
    return nothing
end

function FilterGraphs._allocate_captured_buffer(
    ::TestCapturedContext,
    format,
)
    return zeros(format.element_type, format.shape)
end

FilterGraphs._prepare_captured_frame_status(::TestCapturedContext) =
    FilterGraphs.CapturedFrameStatus(
        zeros(Int32, 1),
        zeros(Int32, 1),
        TestClearCapturedFrameStatus(),
    )

function FilterGraphs._copy_to_captured!(
    ::TestCapturedContext,
    destination,
    source,
)
    copyto!(destination, source)
    return nothing
end

function FilterGraphs._copy_to_captured!(
    context::TestCapturedContext, destination::Vector{Bool}, source::Vector{Bool},
)
    context.closed_copies += 1
    context.closed_copies == context.fail_closed_copy_at && error("injected captured control copy failure")
    index = context.pending_count + 1
    context.pending_destinations[index] = destination
    context.pending_sources[index] = source
    context.pending_count = index
    return nothing
end

function FilterGraphs._copy_from_captured!(
    context::TestCapturedContext,
    destination,
    source,
)
    index = context.pending_count + 1
    index == context.fail_copy_from_at && error("injected captured D2H submission failure")
    index <= length(context.pending_destinations) || error("test captured copy queue is full")
    context.pending_destinations[index] = destination
    context.pending_sources[index] = source
    context.pending_count = index
    return nothing
end

function FilterGraphs._record_captured_graph(
    ::TestCapturedContext,
    frame_status,
    nodes::Tuple,
)
    TEST_CAPTURE_RECORD_COUNT[] += 1
    return TestCapturedExecutable(
        frame_status,
        FilterGraphs.CapturedFrameOutcome(frame_status.value, frame_status.host),
        nodes,
    )
end

function FilterGraphs._launch_captured_graph!(
    context::TestCapturedContext,
    executable::TestCapturedExecutable,
)
    context.fail_launch && error("injected captured launch failure")
    FilterGraphs._enqueue_captured_frame!(
        executable.capture_status,
        executable.nodes,
    )
    return nothing
end

function FilterGraphs._synchronize_captured_graph!(context::TestCapturedContext)
    if context.fail_synchronize
        error("injected captured completion failure")
    end
    for index in 1:context.pending_count
        copyto!(context.pending_destinations[index], context.pending_sources[index])
    end
    context.pending_count = 0
    return nothing
end
