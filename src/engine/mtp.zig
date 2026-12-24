//! Qwen4 multi-token prediction with a separate one-layer decoder and KV cache.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const engine = @import("model.zig");
const Mat = @import("mat.zig").Mat;
const math = @import("math.zig");
const sampler = @import("../tok/sampler.zig");
const prefill = @import("prefill.zig");
const qmat = @import("qmat.zig");
const quantize = @import("quantize.zig");
const trunk_cache = @import("trunk_cache.zig");
const mtp_x = @import("mtp_x.zig");
const mtp_feed = @import("mtp_feed.zig");
const lowrank = @import("lowrank_head.zig");
const predict_trace = @import("predict_trace.zig");
const mem = @import("../mem/mem.zig");

pub const Mtp = struct {
    decoder: engine.Model,
    state: engine.State,
    fc_embedding: Mat,
    fc_hidden: Mat,
    embedding_norm: []const f32,
    hidden_norm: []const f32,
    // The open QSA group's sum after each entry, so truncation can put it back.
    tails: std.ArrayList(f32) = .empty,
    /// The ledger's account for tails (a slot's head: drafts, server/drafts.zig; null: not
    /// counted) and the capacity counted there.
    tails_acct: ?mem.Ram = null,
    tails_held: usize = 0,
    /// Its own device step on the GPU (useGpu, when every matrix fits), or null.
    dev: ?*engine.devstep.Dev = null,
    owned: std.ArrayList([]u8) = .empty, // quantizeExperts' rows
    /// Where device entries' time goes (summed): wall, the norms and embedding row on the
    /// host, the routed experts (CPU), inside GPU calls; drafts are the entries with logits.
    prof: struct { entries: u64 = 0, drafts: u64 = 0, wall_ns: u64 = 0, host_ns: u64 = 0, expert_ns: u64 = 0, gpu_ns: u64 = 0, trips: u64 = 0 } = .{},
    /// The draft vocabulary (draft_vocab.zig): decoder.lm_head is then its rows as int8, and
    /// logits index into it. null: the whole vocabulary (the main model's lm_head).
    vocab: ?[]const u32 = null,
    main_head: Mat,
    /// The routed experts as bitplane rows for VRAM (bitplaneExperts; mtp_x.zig), and when
    /// to hold them there; slots' copies share both (the base head owns them). moe.bp is
    /// set only while held: on the CPU the 4-bit qmat rows are faster in the device step.
    bp_bytes: ?[]align(64) u8 = null,
    bp: ?@import("bpx.zig").Layer = null,
    hold: ?*mtp_x.Hold = null,
    feed_hold: bool = false, // the experts are in VRAM for a prompt's entries (mtp_feed)
    /// The plan reserved the head's experts VRAM (placement.mtp_x): taken at load and
    /// re-taken while there is room, never given back by Hold's window.
    x_planned: bool = false,
    x_failed: bool = false, // its experts failed to load after their room was given: not again
    /// Why drafts run on the host (null: its own device step); said by `where`.
    host_why: ?[]const u8 = "no GPU",
    /// Host drafts' head (ZINC_MTP_LOWRANK): the low-rank head's candidates, k a shard, scored
    /// exactly; lr_check also runs the exact head and counts agreement. head_ns: the head's
    /// time over host_drafts drafts (exact or low-rank).
    lr: ?lowrank.LowRank = null,
    lr_k: usize = 8,
    lr_shards: usize = 16,
    lr_check: bool = false,
    lr_full: []f32 = &.{},
    lr_seen: u64 = 0,
    lr_agree: u64 = 0,
    head_ns: u64 = 0,
    host_drafts: u64 = 0,
    /// ZINC_MTP_CHAIN: drafts chain in VRAM (setChain): each draft's final streams stay in
    /// d.streams, the fuse norms them there, and only the logits row (or the id) comes down.
    chain: bool = false,
    hidden_stale: bool = false, // state.streams is behind the device streams (hidden pulls)
    last_id: u32 = 0, // the last chained draft's logits index (k_argmax)

    /// The main model's embedding and head weights and both checkpoints must outlive Mtp.
    pub fn init(alloc: std.mem.Allocator, model: *const engine.Model, checkpoint: *const engine.Checkpoint) !Mtp {
        const c = &model.cfg;
        if (c.hc_count <= 1) return error.UnsupportedConfig;
        const h = c.hidden_size;
        var decoder = try engine.Model.initMtp(alloc, checkpoint, model);
        errdefer decoder.deinit();
        const a = decoder.arena.allocator();
        const fc_embedding = try checkpoint.mat("mtp.fc_embedding.weight", &.{ h, h });
        const fc_hidden = try checkpoint.mat("mtp.fc_hidden.weight", &.{ h, h });
        const embedding_norm = try checkpoint.vecF32(a, "mtp.pre_fc_norm_embedding.weight", &.{h});
        const hidden_norm = try checkpoint.vecF32(a, "mtp.pre_fc_norm_hidden.weight", &.{h * c.hc_count});
        for (embedding_norm) |*w| w.* += 1;
        for (hidden_norm) |*w| w.* += 1;
        const state = try engine.State.init(alloc, &decoder);
        return .{
            .decoder = decoder,
            .state = state,
            .fc_embedding = fc_embedding,
            .fc_hidden = fc_hidden,
            .embedding_norm = embedding_norm,
            .hidden_norm = hidden_norm,
            .main_head = model.lm_head,
        };
    }

    /// tails' capacity into its account (it only grows; freeTails gives it back).
    fn noteTails(self: *Mtp) void {
        const a = self.tails_acct orelse return;
        const now = self.tails.capacity * @sizeOf(f32);
        mem.ram.getPtr(a).resize(self.tails_held, now);
        self.tails_held = now;
    }

    /// tails freed, and given back to their account.
    pub fn freeTails(self: *Mtp) void {
        if (self.tails_acct) |a| mem.ram.getPtr(a).resize(self.tails_held, 0);
        self.tails_held = 0;
        self.tails.deinit(self.state.allocator);
    }

    pub fn deinit(self: *Mtp) void {
        if (self.dev) |d| d.deinit();
        if (self.state.gpu) |g| self.dropGpu(g);
        for (self.owned.items) |b| self.state.allocator.free(b);
        self.owned.deinit(self.state.allocator);
        if (self.bp_bytes) |b| self.state.allocator.free(b);
        if (self.hold) |h| self.state.allocator.destroy(h);
        if (self.lr) |*l| l.deinit(self.state.allocator);
        self.state.allocator.free(self.lr_full);
        self.freeTails();
        self.state.deinit();
        self.decoder.deinit();
    }

    pub fn setPool(self: *Mtp, pool: *engine.Pool) void {
        self.state.pool = pool;
    }

    /// Run on `gpu`: the shared lm_head is resident already; the head's dense matrices go
    /// up as int8 while VRAM allows. With all of them there, drafts and small feeds take a
    /// device step of their own, and bitplane experts go to VRAM too if the plan has room.
    pub fn useGpu(self: *Mtp, gpu: *engine.Gpu) void {
        defer engine.placement.mtp_pending = 0; // its room is taken now
        // the plan left it no room: the head stays on the CPU
        self.host_why = "the plan left it no VRAM";
        if (engine.placement.current) |p| if (p.vram != null and p.mtp_bytes == 0) return;
        self.state.gpu = gpu;
        self.host_why = "its upload failed";
        const was = gpu.weights;
        gpu.weights = .mtp; // the ledger's account (mem.zig)
        defer gpu.weights = was;
        const keep = engine.placement.keepBytes(); // the operator's VRAM for other programs
        if (self.vocab != null and headQ4(self.decoder.lm_head)) gpu.uploadQ4(self.decoder.lm_head) catch return;
        _ = engine.offload.upload(gpu, &self.decoder, .{ .q8 = true, .acct = .mtp, .reserve = (512 << 20) + keep }) catch return;
        for ([_]Mat{ self.fc_embedding, self.fc_hidden }) |m| {
            if (gpu.find(m) != null or gpu.freeVram() < m.data.len + (64 << 20) + keep) continue;
            (if (engine.Gpu.q8Ok(m)) gpu.uploadQ8(m) else gpu.upload(m)) catch return;
        }
        if (self.dev != null) {
            self.host_why = null;
            return;
        }
        self.host_why = "ZINC_MTP_HOST";
        if (libc.getenv("ZINC_MTP_HOST") != null) return;
        self.host_why = "not all its matrices fit in VRAM";
        if (gpu.find(self.fc_embedding) == null or gpu.find(self.fc_hidden) == null or !engine.devstep.allResident(gpu, &self.decoder)) return;
        // (moe.bp is null here: not the main model's expert cache plan)
        self.host_why = "its device step did not start";
        const d = engine.devstep.Dev.init(self.state.allocator, gpu, &self.decoder) catch return;
        self.host_why = null;
        // its mirror: the working context the plan gave it, past the main mirror's cap
        if (engine.placement.current) |p| if (p.mtp_cap > 0) {
            d.ad_cap = p.mtp_cap;
        };
        d.ad_no_keys = true; // no keys-only layer, no lazy long grant (nothing releases its grant)
        d.bank = @import("round_dev.zig").head_bank;
        self.dev = d;
        self.setChain(chainEnv()) catch {
            d.chain_hid = false;
            d.want_streams = true; // chained drafts read them
            self.chain = false;
        };
        if (self.bp == null) return;
        // only where the plan put them (not the attention mirror's room, and not under
        // ZINC_MTP_XHOST); without a plan (a bench, a test) Hold decides alone. Taken
        // once rounds draft, so both states get timed.
        if (!xPlanned()) return;
        self.hold = self.state.allocator.create(mtp_x.Hold) catch return;
        self.hold.?.* = .{};
        self.x_planned = mtp_x.planned();
        if (self.x_planned) self.takeExperts(); // planned: between steps, not after 128 rounds
    }

    /// The plan has room for the head's experts in VRAM (and ZINC_MTP_XHOST is unset).
    pub fn xPlanned() bool {
        return mtp_x.planned();
    }

    /// ZINC_MTP_CHAIN: the chained-draft path ("0" turns it off; on by default on CUDA, Vulkan, and HIP).
    fn chainEnv() bool {
        const v = std.c.getenv("ZINC_MTP_CHAIN") orelse return true;
        return !std.mem.eql(u8, std.mem.span(v), "0");
    }

    /// Whether drafts chain in VRAM: the chain flag and a device step.
    pub fn chainOn(self: *const Mtp) bool {
        return self.chain and self.dev != null;
    }

    /// Turn the chained-draft path on (its norm weights go to VRAM once) or off. Tests call
    /// it directly; useGpu follows ZINC_MTP_CHAIN.
    pub fn setChain(self: *Mtp, on: bool) !void {
        const d = self.dev orelse {
            self.chain = false;
            return;
        };
        const hal = @import("../gpu/hal.zig");
        if (on and hal.metal) { // k_rms_w is not on Metal yet
            d.chain_hid = false;
            d.want_streams = true;
            self.chain = false;
            return;
        }
        if (on and d.hid_norm == 0) {
            const p = try d.gpu.allocFor(.mtp, self.hidden_norm.len);
            errdefer d.gpu.freeDev(p);
            try d.gpu.put(p, self.hidden_norm);
            try d.owned.append(d.gpa, p);
            d.hid_norm = p;
        }
        d.chain_hid = on and d.hid_norm != 0;
        d.want_streams = !d.chain_hid;
        self.chain = d.chain_hid;
    }

    /// One line: where drafts run, and once it has run, its attention and experts.
    pub fn where(self: *const Mtp, out: *std.Io.Writer) !void {
        if (self.host_why) |why| return out.print("zn: MTP head: drafts on the host ({s})\n", .{why});
        const d = self.dev.?;
        try out.writeAll("zn: MTP head: its own device step");
        const q4 = self.decoder.layers[0].moe.q_gate_up != null;
        const on = if (d.ad) |a| !a.off and a.cap > 0 else false;
        if (self.prof.entries > 0) try out.print(", attention on the {s}, routed experts {s}", .{ if (on) "GPU" else "CPU", if (self.expertsHeld()) "in VRAM" else if (self.x_planned) "on the host (no room yet)" else if (q4) "on the CPU (4-bit)" else "on the CPU" });
        try out.writeAll("\n");
    }

    /// The routed experts as bitplane rows, for VRAM; made once through the cache. Before useGpu.
    pub fn bitplaneExperts(self: *Mtp, cache: ?*trunk_cache.Cache) !void {
        const c = &self.decoder.cfg;
        if (self.bp != null) return;
        const bytes = try mtp_x.build(self.state.allocator, self.state.pool, &self.decoder.layers[0].moe, c, cache);
        errdefer self.state.allocator.free(bytes);
        self.bp = try @import("bpx.zig").layerAt(self.decoder.arena.allocator(), bytes, mtp_x.layout(c), 0, null);
        self.bp_bytes = bytes;
    }

    pub fn expertsHeld(self: *const Mtp) bool {
        return if (self.dev) |d| d.xc != null else false;
    }

    /// The experts into VRAM if there is room, the expert cache giving it back when it holds
    /// enough (else asked for: the cache does not grow into it); between steps.
    pub fn takeExperts(self: *Mtp) void {
        const d = self.dev orelse return;
        const bp = self.bp orelse return;
        // (rows a device step cannot hold never ask the cache for room)
        if (d.xc != null or self.x_failed or !d.gpu.act8 or !@import("bpx.zig").cacheable(bp)) return;
        if (!mtp_x.room(d.gpu, mtp_x.gpuBytes(&self.decoder.cfg))) return;
        // failed with the room free: each retry would cut the cache again once it regrew
        // (a calm), so the head drafts with the host's rows from here
        mtp_x.take(self.state.allocator, d, bp, &self.decoder.cfg) catch |e| {
            self.x_failed = true;
            std.debug.print("zn: MTP head: its experts stay on the host ({s})\n", .{@errorName(e)});
            return;
        };
        self.decoder.layers[0].moe.bp = bp; // (the device step's resident path needs it)
    }

    pub fn giveExperts(self: *Mtp) void {
        if (self.dev) |d| mtp_x.give(d);
        self.decoder.layers[0].moe.bp = null;
        engine.placement.mtp_want.store(0, .monotonic);
    }

    /// After each speculative round (drafted: it had drafts): hold or give back the experts.
    pub fn roundDone(self: *Mtp, drafted: bool) void {
        if (self.feed_hold and drafted) { // taken for a prompt (mtp_feed): Hold's to keep or give back
            self.feed_hold = false;
            if (self.hold == null) self.giveExperts();
        }
        if (self.x_planned) { // the plan's room: (re)take it, and leave Hold out of it
            if (!self.expertsHeld()) self.takeExperts();
            return;
        }
        const h = self.hold orelse return;
        switch (h.round(drafted, self.expertsHeld())) {
            .keep => if (engine.placement.mtp_want.load(.monotonic) > 0) self.takeExperts(), // waiting for room
            .take => self.takeExperts(),
            .give => self.giveExperts(),
        }
    }

    /// Draft over `ids` only (ascending, kept by the caller): their lm_head rows as int8 (as
    /// the GPU holds the full one), 1/8 of its reads at 32K ids.
    /// (4-bit rows in VRAM as the trunk's are: headQ4.)
    pub fn setVocab(self: *Mtp, ids: []const u32) !void {
        const m = try compactRows(self.state.allocator, self.state.pool, self.main_head, ids);
        errdefer self.state.allocator.free(m.data);
        try self.owned.append(self.state.allocator, @constCast(m.data));
        if (self.state.gpu) |g| { // (after useGpu)
            const was = g.weights;
            g.weights = .mtp;
            defer g.weights = was;
            if (headQ4(m)) try g.uploadQ4(m) else try g.upload(m);
        }
        self.decoder.lm_head = m;
        self.vocab = ids;
    }

    /// The head's routed experts as 4-bit rows (group 64) in RAM: ~0.4 GB read 8 experts a
    /// draft at a quarter of the BF16 bytes, instead of 1.6 GB of mapped BF16 pages.
    pub fn quantizeExperts(self: *Mtp) !void {
        return self.quantizeExpertsCached(null);
    }

    /// quantizeExperts through the cache: the 4-bit rows made once, then read.
    pub fn quantizeExpertsCached(self: *Mtp, cache: ?*trunk_cache.Cache) !void {
        const m = &self.decoder.layers[0].moe;
        if (m.q_gate_up != null or m.gate_up.rows == 0) return;
        const fmt: qmat.Format = .{ .bits = 4, .levels = 16, .group = 64 };
        const gpa = self.state.allocator;
        for ([_]Mat{ m.gate_up, m.down }, [_]*?qmat.QMat{ &m.q_gate_up, &m.q_down }) |w, q| {
            const rb = fmt.rowBytes(w.cols);
            const buf = try gpa.alloc(u8, w.rows * rb);
            errdefer gpa.free(buf);
            const Job = struct {
                w: Mat,
                buf: []u8,
                rb: usize,
                fmt: qmat.Format,
                fn work(p: *anyopaque, t: usize) void {
                    const j: *@This() = @ptrCast(@alignCast(p));
                    var row: [qmat.max_cols]f32 = undefined;
                    const per = (j.w.rows + 255) / 256;
                    for (@min(j.w.rows, t * per)..@min(j.w.rows, (t + 1) * per)) |r| {
                        j.w.row(r, row[0..j.w.cols]);
                        _ = quantize.row(j.fmt, .{ .clips = &.{ 1.0, 0.9, 0.8 }, .refit_iters = 2 }, row[0..j.w.cols], j.buf[r * j.rb ..][0..j.rb]);
                    }
                }
            };
            const key = if (cache) |c| c.key(w, .q4, 64) else null;
            if (if (key) |k| cache.?.get(k, buf.len) else null) |b| @memcpy(buf, b) else {
                var job: Job = .{ .w = w, .buf = buf, .rb = rb, .fmt = fmt };
                if (self.state.pool) |pl| pl.run(256, &job, Job.work) else for (0..256) |t| Job.work(&job, t);
                if (key) |k| cache.?.put(k, buf);
            }
            try self.owned.append(gpa, buf);
            q.* = .{ .fmt = fmt, .rows = w.rows, .cols = w.cols, .data = buf };
        }
    }

    /// Forget the head's VRAM copies (not the main model's lm_head and embedding it shares).
    fn dropGpu(self: *Mtp, gpu: *engine.Gpu) void {
        var list: std.ArrayList(Mat) = .empty;
        defer list.deinit(self.state.allocator);
        engine.offload.collect(self.state.allocator, &list, &self.decoder, false) catch return;
        list.appendSlice(self.state.allocator, &.{ self.fc_embedding, self.fc_hidden }) catch return;
        for (list.items) |m| {
            if (m.data.ptr == self.main_head.data.ptr or m.data.ptr == self.decoder.embed.data.ptr) continue;
            gpu.drop(m);
        }
    }

    pub fn reset(self: *Mtp) void {
        self.rewind(0);
    }

    /// Retain the first n entries. The next draft must use pos = n.
    pub fn truncate(self: *Mtp, n: usize) !void {
        if (n > self.state.pos) return error.InvalidPosition;
        self.rewind(n);
    }

    fn rewind(self: *Mtp, n: usize) void {
        const c = &self.decoder.cfg;
        const cache = &self.state.layers[0].attn.?;
        cache.truncate(n);
        const complete = n / c.idx_group;
        const d = c.idx_head_dim;
        cache.groups.truncate(complete);
        cache.tail_n = n % c.idx_group;
        cache.tail_pos3 = self.state.pos3(complete * c.idx_group);
        self.tails.items.len = n * d;
        if (cache.tail_n == 0) @memset(cache.tail, 0) else @memcpy(cache.tail, self.tails.items[(n - 1) * d ..][0..d]);
        self.state.pos = n;
        // the device mirror: its rows past n are gone too, the open group goes back up
        if (self.dev) |dv| if (dv.ad) |a| {
            a.pos = @min(a.pos, n);
            a.sync(&self.state) catch {
                a.stale = true;
            };
        };
    }

    /// Final draft HC streams for chaining. Valid until the next draft call. On the chain
    /// path they stay in VRAM until asked for: one download, then the host copy is current.
    pub fn hidden(self: *Mtp) ![]const f32 {
        if (self.hidden_stale) {
            if (self.dev) |d| {
                try d.gpu.getWithPinned(self.state.streams, d.streams, false);
                self.hidden_stale = false;
            }
        }
        return self.state.streams;
    }

    /// The decoder's input streams for (state_hidden, token), into `streams`.
    fn fuse(self: *Mtp, state_hidden: []const f32, token: u32, streams: []f32) void {
        const c = &self.decoder.cfg;
        const st = &self.state;
        const h = c.hidden_size;
        self.decoder.embed.row(token, st.x);
        math.rmsNorm(st.x, self.embedding_norm, c.rms_norm_eps);
        st.matvec(self.fc_embedding, st.x, st.y);

        @memcpy(st.hc_normed, state_hidden);
        // GemmaRMSNorm covers the full HC width before the per-stream projection.
        math.rmsNorm(st.hc_normed, self.hidden_norm, c.rms_norm_eps);
        // every stream through fc_hidden in one pass over the weights
        st.matmat(self.fc_hidden, c.hc_count, st.hc_normed[0 .. c.hc_count * h], streams[0 .. c.hc_count * h]);
        for (0..c.hc_count) |i| math.axpy(1, st.y, streams[i * h ..][0..h]);
    }

    /// At zero-based position t, consume the final HC streams for token t and the
    /// embedding of token t+1. Return logits for token t+2 (over the draft vocabulary if set:
    /// logit i is token vocab[i]'s). Calls append in order.
    pub fn draftLogits(self: *Mtp, state_hidden: []const f32, token: u32, pos: usize) ![]const f32 {
        return (try self.append(state_hidden, token, pos, true)).?;
    }

    /// draftLogits without the vocabulary head: a teacher-forced cache entry.
    pub fn feed(self: *Mtp, state_hidden: []const f32, token: u32, pos: usize) !void {
        _ = try self.append(state_hidden, token, pos, false);
    }

    /// feed for n entries at once, from the current position: `hiddens` holds the main
    /// model's streams for each ([n][width]). One batched pass, as a prefill chunk.
    pub fn feedBatch(self: *Mtp, hiddens: []const f32, tokens: []const u32) !void {
        const st = &self.state;
        const c = &self.decoder.cfg;
        const n = tokens.len;
        const w = st.streams.len;
        if (n <= 1) {
            if (n == 1) try self.feed(hiddens, tokens[0], st.pos);
            return;
        }
        if (hiddens.len != n * w) return error.InvalidHiddenSize;
        for (tokens) |t| if (t >= c.vocab_size) return error.TokenOutOfRange;
        if (self.dev != null and n <= 8) { // a round's few: device steps
            for (tokens, 0..) |t, i| try self.feed(hiddens[i * w ..][0..w], t, st.pos);
            return;
        }
        const d = c.idx_head_dim;
        try self.tails.ensureUnusedCapacity(st.allocator, n * d);
        self.noteTails();
        const p0 = st.pos;
        if (self.dev) |dv| if (n >= mtp_feed.min_tokens and mtp_feed.enabled()) {
            if (mtp_feed.run(self, dv, hiddens, tokens)) |_| return else |e| if (e != error.Unsupported) {
                self.rewind(p0);
                return e;
            }
        };
        const tail0 = try st.allocator.dupe(f32, st.layers[0].attn.?.tail);
        defer st.allocator.free(tail0);
        errdefer self.rewind(p0);
        var arena = std.heap.ArenaAllocator.init(st.allocator);
        defer arena.deinit();
        var ch = try prefill.Chunk.init(arena.allocator(), &self.decoder, n);
        for (tokens, 0..) |t, i| self.fuse(hiddens[i * w ..][0..w], t, prefill.row(ch.streams, i, w));
        try prefill.layers(&self.decoder, st, &ch, tokens, p0);
        // each entry's open-group sum, as attention's prep adds the index keys
        const id = (c.idx_heads + 1) * d;
        for (0..n) |i| {
            math.axpy(1, prefill.row(ch.iq, i, id)[c.idx_heads * d ..], tail0);
            if ((p0 + i + 1) % c.idx_group == 0) @memset(tail0, 0);
            self.tails.appendSliceAssumeCapacity(tail0);
        }
        st.pos = p0 + n;
    }

    fn append(self: *Mtp, state_hidden: []const f32, token: u32, pos: usize, want_logits: bool) !?[]const f32 {
        return self.appendAt(state_hidden, token, pos, want_logits, false);
    }

    /// append with the streams chained in VRAM: the last draft's final streams are the input.
    /// argmax_only: the step argmaxes the logits row on the device and sets last_id.
    fn appendChain(self: *Mtp, token: u32, pos: usize, want_logits: bool, argmax_only: bool) !?[]const f32 {
        return self.appendAt(null, token, pos, want_logits, argmax_only);
    }

    fn appendAt(self: *Mtp, state_hidden: ?[]const f32, token: u32, pos: usize, want_logits: bool, argmax_only: bool) !?[]const f32 {
        const st = &self.state;
        const c = &self.decoder.cfg;
        if (pos != st.pos) return error.InvalidPosition;
        if (state_hidden) |h| {
            if (h.len != st.streams.len) return error.InvalidHiddenSize;
        } else if (self.dev == null) return error.InvalidHiddenSize; // the chain runs on a device step
        if (token >= c.vocab_size) return error.TokenOutOfRange;

        try self.tails.ensureUnusedCapacity(st.allocator, c.idx_head_dim);
        self.noteTails();
        errdefer self.rewind(pos);
        const logits = if (self.dev) |d| try self.devAppend(d, state_hidden, token, want_logits, argmax_only) else blk: {
            self.fuse(state_hidden.?, token, st.streams);
            predict_trace.draft_open = st.ptrace;
            predict_trace.draft_x_fresh = false;
            _ = try self.decoder.stepFromStreams(st, token, false, null);
            predict_trace.draft_open = false;
            break :blk if (want_logits) try self.hostHead() else null;
        };
        self.tails.appendSliceAssumeCapacity(st.layers[0].attn.?.tail);
        return logits;
    }

    /// One chained draft: the previous draft's streams stay in d.streams. want_row: the
    /// logits row comes down (for the confidence); otherwise k_argmax picks on the device
    /// and only the 4-byte id comes down.
    pub const ChainDraft = struct { id: u32, index: usize, logits: ?[]const f32 = null };
    pub fn draftChain(self: *Mtp, token: u32, pos: usize, want_row: bool) !ChainDraft {
        const lg = try self.appendChain(token, pos, true, !want_row);
        if (lg) |row| {
            const j = @as(usize, sampler.argmax(row));
            return .{ .id = if (self.vocab) |v| v[j] else @as(u32, @intCast(j)), .index = j, .logits = row };
        }
        const i = self.last_id;
        return .{ .id = if (self.vocab) |v| v[i] else i, .index = i };
    }

    /// A draft and its probability, both made on the device: 33 floats down, not the row
    /// (state.logits stays as it was). hidden null: the last draft's streams, as draftChain.
    pub const TopDraft = struct { id: u32, conf: f32 };
    pub fn topOn(self: *const Mtp) bool {
        const hal = @import("../gpu/hal.zig");
        const S = struct {
            var on: ?bool = null;
        };
        if (S.on == null) S.on = if (libc.getenv("ZINC_MTP_TOP")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        return S.on.? and hal.vulkan() and self.dev != null and self.lr == null and !self.state.ptrace and self.dev.?.host_xl.len > @import("round_dev.zig").argmax_split;
    }
    pub fn draftTop(self: *Mtp, state_hidden: ?[]const f32, token: u32, pos: usize) !TopDraft {
        const d = self.dev.?;
        d.conf_step = true;
        defer d.conf_step = false;
        _ = try self.appendAt(state_hidden, token, pos, true, true);
        const i = self.last_id;
        return .{ .id = if (self.vocab) |v| v[i] else i, .conf = d.step_conf };
    }

    /// The low-rank head of rank r over the head's lm_head rows (after setVocab).
    pub fn useLowRank(self: *Mtp, r: usize, iters: usize) !void {
        if (self.lr != null) return;
        self.lr = try lowrank.LowRank.build(self.state.allocator, self.state.pool, self.decoder.lm_head, r, iters, 0x10a);
    }

    /// A host draft's logits from st.x: the exact head's, or the low-rank candidates' (the
    /// rest -inf).
    fn hostHead(self: *Mtp) ![]const f32 {
        const st = &self.state;
        const lm = self.decoder.lm_head;
        const x = st.x[0..lm.cols];
        const lg = st.logits[0..lm.rows];
        const t0 = engine.Gpu.now();
        self.host_drafts += 1;
        const l = &(self.lr orelse {
            st.matvec(lm, x, lg);
            self.head_ns += engine.Gpu.now() - t0;
            return lg;
        });
        const id = l.argmax(st.pool, lm, x, self.lr_k, self.lr_shards, lg);
        self.head_ns += engine.Gpu.now() - t0;
        if (self.lr_check) {
            if (self.lr_full.len == 0) self.lr_full = try st.allocator.alloc(f32, lm.rows);
            st.matvec(lm, x, self.lr_full);
            self.lr_seen += 1;
            self.lr_agree += @intFromBool(sampler.argmax(self.lr_full) == id);
        }
        return lg;
    }

    /// append on the head's device step: the norms here, the fusion and the layer there.
    /// state_hidden null: the chain path, the streams already in d.streams.
    fn devAppend(self: *Mtp, d: *engine.devstep.Dev, state_hidden: ?[]const f32, token: u32, want_logits: bool, argmax_only: bool) !?[]const f32 {
        if (want_logits) mtp_feed.drop(d); // the prompt is done: its VRAM back
        const c = &self.decoder.cfg;
        const st = &self.state;
        const now = engine.Gpu.now;
        const w0 = now();
        const e0 = st.step_prof.moe;
        const g0 = d.gpu.busy_ns;
        const r0 = d.gpu.trips;
        const p = &self.prof;
        defer {
            p.entries += 1;
            p.drafts += @intFromBool(want_logits);
            p.wall_ns += now() - w0;
            if (self.hold) |h| h.add(now() - w0);
            p.expert_ns += st.step_prof.moe - e0;
            p.gpu_ns += d.gpu.busy_ns - g0;
            p.trips += d.gpu.trips - r0;
        }
        self.decoder.embed.row(token, st.x);
        math.rmsNorm(st.x, self.embedding_norm, c.rms_norm_eps);
        var fin: engine.devstep.Dev.Fuse = undefined;
        if (state_hidden) |h| {
            @memcpy(st.hc_normed, h);
            math.rmsNorm(st.hc_normed, self.hidden_norm, c.rms_norm_eps);
            fin = .{ .emb = st.x[0..c.hidden_size], .hid = st.hc_normed, .fc_e = self.fc_embedding, .fc_h = self.fc_hidden };
        } else {
            fin = .{ .emb = st.x[0..c.hidden_size], .hid = &.{}, .fc_e = self.fc_embedding, .fc_h = self.fc_hidden, .hid_dev = true };
        }
        if (d.ad) |a| if (!a.stale and a.pos != st.pos) try a.sync(st); // after a truncation
        p.host_ns += now() - w0;
        const r = if (argmax_only) blk: {
            d.greedy_step = true;
            defer d.greedy_step = false;
            break :blk try d.stepFused(&self.decoder, st, token, true, null, fin);
        } else try d.stepFused(&self.decoder, st, token, want_logits, null, fin);
        if (d.chain_hid) self.hidden_stale = true; // the streams stayed in VRAM
        if (argmax_only) self.last_id = d.step_id;
        return r;
    }

    /// The draft: the argmax over the draft vocabulary (all of it without one).
    pub fn draftNext(self: *Mtp, state_hidden: []const f32, token: u32, pos: usize) !u32 {
        const i = sampler.argmax(try self.draftLogits(state_hidden, token, pos));
        const out: u32 = if (self.vocab) |v| v[i] else @intCast(i);
        if (self.state.ptrace) {
            predict_trace.mtpDraft(out, self.state.pos - 1, try self.hidden(), if (predict_trace.draft_x_fresh) predict_trace.draft_x[0..self.decoder.cfg.hidden_size] else null);
            predict_trace.draft_x_fresh = false;
        }
        return out;
    }
};

/// Whether a draft vocabulary's rows go up as 4-bit where the trunk's do: they only choose
/// drafts, the verifier decides. ZINC_MTP_HEAD_Q4=0: int8.
fn headQ4(m: Mat) bool {
    if (!@import("../gpu/hal.zig").vulkan() or !@import("gpu_prec.zig").trunk_q4 or m.enc != .q8r64) return false;
    return if (libc.getenv("ZINC_MTP_HEAD_Q4")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
}

/// Rows `ids` of lm as q8r64 (f32 when cols is not whole 64s); the caller frees .data.
pub fn compactRows(gpa: std.mem.Allocator, pool: ?*engine.Pool, lm: Mat, ids: []const u32) !Mat {
    const q8 = lm.cols % 64 == 0;
    const rb = if (q8) @import("mat.zig").q8RowBytes(lm.cols) else 4 * lm.cols;
    const buf = try gpa.alloc(u8, ids.len * rb);
    @memset(buf, 0);
    const Job = struct {
        lm: Mat,
        ids: []const u32,
        buf: []u8,
        rb: usize,
        q8: bool,
        fn work(p: *anyopaque, t: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            var row: [qmat.max_cols]f32 = undefined;
            const per = (j.ids.len + 63) / 64;
            for (@min(j.ids.len, t * per)..@min(j.ids.len, (t + 1) * per)) |i| {
                const w = row[0..j.lm.cols];
                j.lm.row(j.ids[i], w);
                const out = j.buf[i * j.rb ..][0..j.rb];
                if (j.q8) @import("gpu.zig").quantRowQ8(w, out) else @memcpy(out, std.mem.sliceAsBytes(w));
            }
        }
    };
    var job: Job = .{ .lm = lm, .ids = ids, .buf = buf, .rb = rb, .q8 = q8 };
    if (pool) |pl| pl.run(64, &job, Job.work) else for (0..64) |t| Job.work(&job, t);
    return .{ .enc = if (q8) .q8r64 else .f32, .rows = ids.len, .cols = lm.cols, .data = buf };
}

const testing = std.testing;

/// A random BF16 MTP head shaped for `c`, as safetensors bytes (tests only).
pub fn tinyMtpFile(a: std.mem.Allocator, c: engine.Config) ![]const u8 {
    const h = c.hidden_size;
    const width = h * c.hc_count;
    const q = c.num_heads * c.head_dim;
    const kv = c.num_kv_heads * c.head_dim;
    const d = c.idx_head_dim;
    const i = c.moe_inter;
    const s = c.shared_inter;
    const tensors = [_]struct { []const u8, []const usize }{
        .{ "fc_embedding.weight", &.{ h, h } },
        .{ "fc_hidden.weight", &.{ h, h } },
        .{ "pre_fc_norm_embedding.weight", &.{h} },
        .{ "pre_fc_norm_hidden.weight", &.{width} },
        .{ "hyper_connection_mixer.hc_norm.weight", &.{width} },
        .{ "hyper_connection_mixer.input_mix_weight_down.weight", &.{ c.hc_lowrank, width } },
        .{ "hyper_connection_mixer.input_mix_weight_up.weight", &.{ width, c.hc_lowrank } },
        .{ "layers.0.attn_hyper_connection.hc_norm.weight", &.{width} },
        .{ "layers.0.attn_hyper_connection.input_mix_weight_down.weight", &.{ c.hc_lowrank, width } },
        .{ "layers.0.attn_hyper_connection.input_mix_weight_up.weight", &.{ width, c.hc_lowrank } },
        .{ "layers.0.attn_hyper_connection.block_inject_weight.weight", &.{ c.hc_count, width } },
        .{ "layers.0.mlp_hyper_connection.hc_norm.weight", &.{width} },
        .{ "layers.0.mlp_hyper_connection.input_mix_weight_down.weight", &.{ c.hc_lowrank, width } },
        .{ "layers.0.mlp_hyper_connection.input_mix_weight_up.weight", &.{ width, c.hc_lowrank } },
        .{ "layers.0.mlp_hyper_connection.block_inject_weight.weight", &.{ c.hc_count, width } },
        .{ "layers.0.self_attn.q_proj.weight", &.{ 2 * q, h } },
        .{ "layers.0.self_attn.k_proj.weight", &.{ kv, h } },
        .{ "layers.0.self_attn.v_proj.weight", &.{ kv, h } },
        .{ "layers.0.self_attn.o_proj.weight", &.{ h, q } },
        .{ "layers.0.self_attn.q_norm.weight", &.{c.head_dim} },
        .{ "layers.0.self_attn.k_norm.weight", &.{c.head_dim} },
        .{ "layers.0.self_attn.indexer.index_qk_proj.weight", &.{ (c.idx_heads + 1) * d, h } },
        .{ "layers.0.self_attn.indexer.q_layernorm.weight", &.{d} },
        .{ "layers.0.self_attn.indexer.k_layernorm.weight", &.{d} },
        .{ "layers.0.mlp.gate.weight", &.{ c.num_experts, h } },
        .{ "layers.0.mlp.experts.gate_up_proj", &.{ c.num_experts, 2 * i, h } },
        .{ "layers.0.mlp.experts.down_proj", &.{ c.num_experts, h, i } },
        .{ "layers.0.mlp.shared_expert.gate_proj.weight", &.{ s, h } },
        .{ "layers.0.mlp.shared_expert.up_proj.weight", &.{ s, h } },
        .{ "layers.0.mlp.shared_expert.down_proj.weight", &.{ h, s } },
        .{ "layers.0.mlp.shared_expert_gate.weight", &.{ 1, h } },
    };

    var header: std.Io.Writer.Allocating = .init(a);
    const w = &header.writer;
    try w.writeByte('{');
    var payload_len: usize = 0;
    for (tensors, 0..) |tensor, index| {
        const name, const shape = tensor;
        var size: usize = 2;
        for (shape) |dim| size *= dim;
        if (index != 0) try w.writeByte(',');
        try w.print("\"mtp.{s}\":{{\"dtype\":\"BF16\",\"shape\":", .{name});
        try std.json.Stringify.value(shape, .{}, w);
        try w.print(",\"data_offsets\":[{d},{d}]}}", .{ payload_len, payload_len + size });
        payload_len += size;
    }
    try w.writeByte('}');
    const header_len = std.mem.alignForward(usize, header.written().len, 8);
    const file = try a.alloc(u8, 8 + header_len + payload_len);
    std.mem.writeInt(u64, file[0..8], header_len, .little);
    @memset(file[8..][0..header_len], ' ');
    @memcpy(file[8..][0..header.written().len], header.written());
    var prng = std.Random.DefaultPrng.init(710);
    const rng = prng.random();
    var offset = 8 + header_len;
    while (offset < file.len) : (offset += 2) {
        const value = (rng.float(f32) - 0.5) * 0.2;
        const bits = @import("../pack/safetensors.zig").f32ToBf16(value);
        std.mem.writeInt(u16, file[offset..][0..2], bits, .little);
    }
    return file;
}

// Scalar fusion oracle. Read raw norm weights and use one RMS over all HC streams.
fn referenceFusion(a: std.mem.Allocator, model: *const engine.Model, ckpt: *const engine.Checkpoint, hidden_state: []const f32, token: u32, out: []f32) !void {
    const c = &model.cfg;
    const h = c.hidden_size;
    const embed = try a.alloc(f32, h);
    const embed_row = try a.alloc(f32, h);
    const hidden_row = try a.alloc(f32, h);
    model.embed.row(token, embed);
    const nw_embed = try ckpt.vecF32(a, "mtp.pre_fc_norm_embedding.weight", &.{h});
    const nw_hidden = try ckpt.vecF32(a, "mtp.pre_fc_norm_hidden.weight", &.{hidden_state.len});
    const fc_embed = try ckpt.mat("mtp.fc_embedding.weight", &.{ h, h });
    const fc_hidden = try ckpt.mat("mtp.fc_hidden.weight", &.{ h, h });

    var e_sq: f64 = 0;
    var h_sq: f64 = 0;
    for (embed) |v| e_sq += @as(f64, v) * v;
    for (hidden_state) |v| h_sq += @as(f64, v) * v;
    const e_rms = @sqrt(e_sq / @as(f64, @floatFromInt(h)) + c.rms_norm_eps);
    const h_rms = @sqrt(h_sq / @as(f64, @floatFromInt(hidden_state.len)) + c.rms_norm_eps);
    for (0..h) |row| {
        fc_embed.row(row, embed_row);
        fc_hidden.row(row, hidden_row);
        var e_sum: f64 = 0;
        for (embed_row, embed, nw_embed) |weight, v, nw| e_sum += @as(f64, weight) * v * (1 + @as(f64, nw));
        for (0..c.hc_count) |stream| {
            const start = stream * h;
            var h_sum: f64 = 0;
            for (hidden_row, hidden_state[start..][0..h], nw_hidden[start..][0..h]) |weight, v, nw| {
                h_sum += @as(f64, weight) * v * (1 + @as(f64, nw));
            }
            out[start + row] = @floatCast(e_sum / e_rms + h_sum / h_rms);
        }
    }
}

test "tiny MTP loads BF16, matches scalar fusion, and replays after truncation" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var base_ckpt = engine.Checkpoint.init(gpa);
    defer base_ckpt.deinit();
    try base_ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &base_ckpt, engine.testdata.config);
    defer model.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = "model-mtp.safetensors";
    try tmp.dir.writeFile(testing.io, .{ .sub_path = file, .data = try tinyMtpFile(a, model.cfg) });
    const path = try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path, file });
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addFile(testing.io, path);
    try testing.expectEqual(@as(usize, 31), ckpt.map.count());

    var mtp = try Mtp.init(gpa, &model, &ckpt);
    defer mtp.deinit();
    var main_state = try engine.State.init(gpa, &model);
    defer main_state.deinit();
    var ref_state = try engine.State.init(gpa, &mtp.decoder);
    defer ref_state.deinit();

    var initial_logits: []const f32 = undefined;
    const inputs = [_]u32{ 231, 101, 88, 175, 303, 257, 283, 173, 28, 7, 7, 34, 175 };
    for (0..inputs.len - 1) |pos| {
        const next = inputs[pos + 1];
        _ = try model.step(&main_state, inputs[pos], false);
        try referenceFusion(a, &model, &ckpt, main_state.streams, next, ref_state.streams);
        mtp.fuse(main_state.streams, next, mtp.state.streams);
        for (try mtp.hidden(), ref_state.streams) |got, want| try testing.expectApproxEqAbs(want, got, 1e-6);

        const expected = (try mtp.decoder.stepFromStreams(&ref_state, next, true, null)).?;
        const got = try mtp.draftLogits(main_state.streams, next, pos);
        try testing.expectEqual(model.cfg.vocab_size, got.len);
        try testing.expectEqual(model.cfg.hidden_size * model.cfg.hc_count, (try mtp.hidden()).len);
        for (got, expected) |logit, want| {
            try testing.expect(std.math.isFinite(logit));
            try testing.expectApproxEqAbs(want, logit, 1e-6);
        }
        const saved = try a.dupe(f32, got);
        if (pos == 0) initial_logits = saved;
        // Run a chained branch, then recover the exact teacher-forced cache.
        _ = try mtp.draftNext(try mtp.hidden(), sampler.argmax(saved), pos + 1);
        try mtp.truncate(pos);
        try testing.expectEqual(sampler.argmax(expected), try mtp.draftNext(main_state.streams, next, pos));
        try testing.expectEqualSlices(f32, saved, mtp.state.logits);
    }
    try testing.expectError(error.InvalidPosition, mtp.truncate(inputs.len));
    try testing.expectError(error.InvalidPosition, mtp.draftNext(main_state.streams, 0, 0));
    mtp.reset();
    main_state.reset(&model);
    _ = try model.step(&main_state, inputs[0], false);
    try testing.expectError(error.InvalidHiddenSize, mtp.draftNext(main_state.x, inputs[1], 0));
    try testing.expectError(error.TokenOutOfRange, mtp.draftNext(main_state.streams, @intCast(model.cfg.vocab_size), 0));
    try testing.expectEqualSlices(f32, initial_logits, try mtp.draftLogits(main_state.streams, inputs[1], 0));
}

test "4-bit routed experts keep the head's logits close to the BF16 ones" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var base_ckpt = engine.Checkpoint.init(gpa);
    defer base_ckpt.deinit();
    try base_ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &base_ckpt, engine.testdata.config);
    defer model.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(try tinyMtpFile(arena.allocator(), model.cfg));
    var heads: [2]Mtp = undefined;
    for (&heads) |*h| h.* = try Mtp.init(gpa, &model, &ckpt);
    defer for (&heads) |*h| h.deinit();
    try heads[1].quantizeExperts();
    try testing.expect(heads[1].decoder.layers[0].moe.q_gate_up != null);
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    var err: f64 = 0;
    var mag: f64 = 0;
    for ([_]u32{ 231, 101, 88, 175, 303, 257, 283, 173 }, 0..) |t, pos| {
        _ = try model.step(&st, t, false);
        const want = try arena.allocator().dupe(f32, try heads[0].draftLogits(st.streams, t, pos));
        const got = try heads[1].draftLogits(st.streams, t, pos);
        for (want, got) |x, y| {
            err += @abs(x - y);
            mag += @abs(x);
        }
    }
    try testing.expect(err < 0.1 * mag);
    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try heads[1].where(&w);
    try testing.expectEqualStrings("zn: MTP head: drafts on the host (no GPU)\n", w.buffered());
}

test "a draft vocabulary drafts the argmax over its ids, and full drafts are unchanged" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var base_ckpt = engine.Checkpoint.init(gpa);
    defer base_ckpt.deinit();
    try base_ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &base_ckpt, engine.testdata.config);
    defer model.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(try tinyMtpFile(arena.allocator(), model.cfg));
    var heads: [2]Mtp = undefined;
    for (&heads) |*h| h.* = try Mtp.init(gpa, &model, &ckpt);
    defer for (&heads) |*h| h.deinit();
    var ids: [100]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast(3 * i + 1);
    try heads[1].setVocab(&ids);
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    for ([_]u32{ 231, 101, 88, 175, 303, 257, 283, 173 }, 0..) |t, pos| {
        _ = try model.step(&st, t, false);
        const full = try heads[0].draftLogits(st.streams, t, pos);
        var best: u32 = ids[0];
        for (ids) |i| if (full[i] > full[best]) {
            best = i;
        };
        try testing.expectEqual(best, try heads[1].draftNext(st.streams, t, pos));
        try testing.expectEqual(ids.len, heads[1].state.logits[0..heads[1].decoder.lm_head.rows].len);
    }
}

test "host drafts through the low-rank head: the exact head's drafts, agreement counted" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var base_ckpt = engine.Checkpoint.init(gpa);
    defer base_ckpt.deinit();
    try base_ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &base_ckpt, engine.testdata.config);
    defer model.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(try tinyMtpFile(arena.allocator(), model.cfg));
    var heads: [2]Mtp = undefined;
    for (&heads) |*h| h.* = try Mtp.init(gpa, &model, &ckpt);
    defer for (&heads) |*h| h.deinit();
    try heads[1].useLowRank(32, 2);
    heads[1].lr_check = true;
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    const toks = [_]u32{ 231, 101, 88, 175, 303, 257, 283, 173 };
    for (toks, 0..) |t, pos| {
        _ = try model.step(&st, t, false);
        try testing.expectEqual(try heads[0].draftNext(st.streams, t, pos), try heads[1].draftNext(st.streams, t, pos));
    }
    try testing.expect(heads[1].lr_seen == toks.len and heads[1].lr_agree == toks.len and heads[1].host_drafts == toks.len);
}

test "compact q8 rows score as the full matrix's rows" {
    const gpa = testing.allocator;
    const V = 300;
    const H = 128;
    const w = try gpa.alloc(u16, V * H);
    defer gpa.free(w);
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    const bf = @import("../pack/safetensors.zig");
    for (w) |*v| v.* = bf.f32ToBf16(r.floatNorm(f32));
    const lm: Mat = .{ .enc = .bf16, .rows = V, .cols = H, .data = std.mem.sliceAsBytes(w) };
    var ids: [40]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast(7 * i + 2);
    const m = try compactRows(gpa, null, lm, &ids);
    defer gpa.free(m.data);
    try testing.expectEqual(.q8r64, m.enc);
    var x: [H]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32);
    var got: [40]f32 = undefined;
    var want: [40]f32 = undefined;
    @import("mat.zig").matvec(m, &x, &got);
    @import("mat.zig").matvecGather(lm, &x, &ids, &want);
    for (got, want) |g, e| try testing.expectApproxEqAbs(e, g, 0.02 * @sqrt(@as(f32, H)));
}

test "k_rms_w on the GPU equals math.rmsNorm bit for bit" {
    const hal = @import("../gpu/hal.zig");
    if (hal.metal) return @import("../testkit.zig").skip("k_rms_w is not on Metal", .{});
    const Gpu = @import("gpu.zig").Gpu;
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return @import("../testkit.zig").noGpu("no GPU", .{});
    defer gpu.deinit();
    const f = try gpu.func("k_rms_w");
    var prng = std.Random.DefaultPrng.init(0x51);
    const r = prng.random();
    const eps: f32 = 1e-6;
    // one launch and its bits against the host norm
    const Check = struct {
        fn run(g: *Gpu, k: @import("../gpu/hal.zig").Func, x: []const f32, w: []const f32, want: []const f32, e: f32) !void {
            const dx = try g.allocF32(x.len);
            defer g.freeDev(dx);
            const dw = try g.allocF32(w.len);
            defer g.freeDev(dw);
            const dout = try g.allocF32(x.len);
            defer g.freeDev(dout);
            try g.put(dx, x);
            try g.put(dw, w);
            var xp = dx;
            var wp = dw;
            var op = dout;
            var n: u32 = @intCast(x.len);
            var ep = e;
            var p = [_]?*anyopaque{ &xp, &wp, &op, &n, &ep };
            try g.launch(k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
            const got = try g.gpa.alloc(f32, x.len);
            defer g.gpa.free(got);
            try g.get(got, dout);
            for (got, want) |gv, wv| try testing.expectEqual(@as(u32, @bitCast(wv)), @as(u32, @bitCast(gv)));
        }
    };
    for ([_]usize{ 2048, 8192 }) |n| {
        const x = try gpa.alloc(f32, n);
        defer gpa.free(x);
        const w = try gpa.alloc(f32, n);
        defer gpa.free(w);
        for (0..8) |_| {
            for (x) |*v| v.* = r.floatNorm(f32);
            for (w) |*v| v.* = 1 + r.floatNorm(f32);
            const want = try gpa.dupe(f32, x);
            defer gpa.free(want);
            math.rmsNorm(want, w, eps);
            try Check.run(gpu, f, x, w, want, eps);
        }
    }
    // the exact hidden streams of a tiny-model draft, with the head's own norm weights
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var base_ckpt = engine.Checkpoint.init(gpa);
    defer base_ckpt.deinit();
    try base_ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &base_ckpt, engine.testdata.config);
    defer model.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(try tinyMtpFile(arena.allocator(), model.cfg));
    var mtp = try Mtp.init(gpa, &model, &ckpt);
    defer mtp.deinit();
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    const toks = [_]u32{ 231, 101, 88, 175, 303, 257 };
    for (toks, 0..) |t, pos| {
        _ = try model.step(&st, t, false);
        const want = try gpa.dupe(f32, st.streams);
        defer gpa.free(want);
        math.rmsNorm(want, mtp.hidden_norm, model.cfg.rms_norm_eps);
        try Check.run(gpu, f, st.streams, mtp.hidden_norm, want, model.cfg.rms_norm_eps);
        _ = try mtp.draftLogits(st.streams, t, pos);
        const hid = try mtp.hidden();
        const want2 = try gpa.dupe(f32, hid);
        defer gpa.free(want2);
        math.rmsNorm(want2, mtp.hidden_norm, model.cfg.rms_norm_eps);
        try Check.run(gpu, f, hid, mtp.hidden_norm, want2, model.cfg.rms_norm_eps);
    }
}

test "chained MTP drafts on the GPU match the host chain, draft by draft" {
    const hal = @import("../gpu/hal.zig");
    if (hal.metal) return @import("../testkit.zig").skip("the MTP chain is not on Metal", .{});
    const Gpu = @import("gpu.zig").Gpu;
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return @import("../testkit.zig").noGpu("no GPU", .{});
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var base_ckpt = engine.Checkpoint.init(gpa);
    defer base_ckpt.deinit();
    try base_ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &base_ckpt, engine.testdata.config);
    defer model.deinit();
    try gpu.uploadQ8(model.lm_head);
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(try tinyMtpFile(a, model.cfg));
    var heads: [2]Mtp = undefined;
    for (&heads) |*h| h.* = try Mtp.init(gpa, &model, &ckpt);
    defer for (&heads) |*h| h.deinit();
    for (&heads) |*h| h.useGpu(gpu);
    if (heads[0].dev == null) return @import("../testkit.zig").noGpu("the MTP head has no device step", .{});
    try heads[0].setChain(false); // the host chain, exactly as before
    try heads[1].setChain(true); // the chained one
    try testing.expect(heads[1].chainOn());

    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    const w = st.streams.len;
    const prompt = [_]u32{ 231, 101, 88, 175, 303, 257, 283, 173 };
    var hid: [prompt.len][]f32 = undefined;
    for (prompt, 0..) |t, i| {
        _ = try model.step(&st, t, false);
        hid[i] = try a.dupe(f32, st.streams);
    }
    // the prompt's teacher-forced entries: entry pos pairs position pos's streams with pos+1
    for (0..prompt.len - 1) |pos| for (&heads) |*h| try h.feed(hid[pos], prompt[pos + 1], pos);
    try testing.expectEqual(prompt.len - 1, heads[0].state.pos);
    try testing.expectEqual(heads[0].state.pos, heads[1].state.pos);

    const Chain = struct {
        fn run(hs: []Mtp, first: []const f32, pending: u32, depth: usize, want_row: bool) !void {
            const p0 = hs[0].state.pos;
            try testing.expectEqual(p0, hs[1].state.pos);
            var tok: u32 = pending;
            for (0..depth) |n| {
                const pos = p0 + n;
                if (n == 0) {
                    const la = try hs[0].draftLogits(first, tok, pos);
                    const lb = try hs[1].draftLogits(first, tok, pos);
                    try testing.expectEqualSlices(f32, la, lb);
                    tok = sampler.argmax(la);
                    try testing.expectEqual(tok, sampler.argmax(lb));
                } else {
                    const h = try hs[0].hidden();
                    const la = try hs[0].draftLogits(h, tok, pos);
                    const rb = try hs[1].draftChain(tok, pos, want_row);
                    if (want_row) try testing.expectEqualSlices(f32, la, rb.logits.?);
                    try testing.expectEqual(sampler.argmax(la), rb.id);
                    tok = rb.id;
                }
                try testing.expectEqual(pos + 1, hs[0].state.pos);
                try testing.expectEqual(pos + 1, hs[1].state.pos);
                try testing.expectEqualSlices(f32, try hs[0].hidden(), try hs[1].hidden());
            }
            try hs[0].truncate(p0 + 1);
            try hs[1].truncate(p0 + 1);
            try testing.expectEqual(hs[0].state.pos, hs[1].state.pos);
        }
    };
    try Chain.run(&heads, hid[prompt.len - 1], 11, 8, true);
    // a round where the verifier accepted a few rows, fed into both heads
    const acc = [_]u32{ 44, 55, 66 };
    const hb = try a.alloc(f32, acc.len * w);
    for (0..acc.len) |i| @memcpy(hb[i * w ..][0..w], hid[i]);
    for (&heads) |*h| try h.feedBatch(hb, &acc);
    try testing.expectEqual(heads[0].state.pos, heads[1].state.pos);
    try Chain.run(&heads, hid[2], 77, 6, true);
    try Chain.run(&heads, hid[1], 99, 5, false); // the id-only (k_argmax) chain
    if (heads[1].topOn()) { // the pick and its probability from the device, first draft and chained
        const at = heads[0].state.pos;
        var t: u32 = 13;
        for (0..6) |n| {
            const la = try heads[0].draftLogits(if (n == 0) hid[2] else try heads[0].hidden(), t, at + n);
            const r = try heads[1].draftTop(if (n == 0) hid[2] else null, t, at + n);
            const j = sampler.argmax(la);
            try testing.expectEqual(j, r.id);
            try testing.expectApproxEqAbs(@import("spec.zig").topProb(la, j), r.conf, 1e-5);
            try testing.expectEqualSlices(f32, try heads[0].hidden(), try heads[1].hidden());
            t = r.id;
        }
        for (&heads) |*h| try h.truncate(at + 1);
    }

    // trips: the host chain brings back streams and logits; the chained one only logits
    const p0 = heads[0].state.pos;
    const t0 = gpu.trips;
    var tok: u32 = 5;
    for (0..8) |n| {
        const lg = try heads[0].draftLogits(if (n == 0) hid[0] else try heads[0].hidden(), tok, p0 + n);
        tok = sampler.argmax(lg);
    }
    // g.trips counts the synchronizing gets; a host chain's streams copy is a raw
    // backend copy the counter does not count, so count it here: one a draft.
    const trips_host = gpu.trips - t0 + 8;
    try heads[0].truncate(p0 + 1);
    const t1 = gpu.trips;
    tok = 5;
    for (0..8) |n| {
        if (n == 0) {
            const lg = try heads[1].draftLogits(hid[0], tok, p0);
            tok = sampler.argmax(lg);
        } else tok = (try heads[1].draftChain(tok, p0 + n, true)).id;
    }
    const trips_chain = gpu.trips - t1;
    try heads[1].truncate(p0 + 1);
    std.debug.print("MTP chain, 8 drafts: host chain {d} round trips, chained {d}\n", .{ trips_host, trips_chain });
    try testing.expect(trips_chain < trips_host);
}

test "a prompt's entries fed on the GPU leave the head as the CPU's feed does" {
    const hal = @import("../gpu/hal.zig");
    if (hal.metal) return @import("../testkit.zig").skip("the GPU feed is not on Metal", .{});
    const Gpu = @import("gpu.zig").Gpu;
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return @import("../testkit.zig").noGpu("no GPU", .{});
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var base_ckpt = engine.Checkpoint.init(gpa);
    defer base_ckpt.deinit();
    try base_ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &base_ckpt, engine.testdata.config);
    defer model.deinit();
    try gpu.uploadQ8(model.lm_head);
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(try tinyMtpFile(a, model.cfg));
    var heads: [2]Mtp = undefined;
    for (&heads) |*h| h.* = try Mtp.init(gpa, &model, &ckpt);
    defer for (&heads) |*h| h.deinit();
    for (&heads) |*h| h.useGpu(gpu);
    if (heads[0].dev == null) return @import("../testkit.zig").noGpu("the MTP head has no device step", .{});
    const was = mtp_feed.off;
    defer mtp_feed.off = was;
    const pd = @import("prefill_dev.zig");

    const c = &model.cfg;
    const w = heads[0].state.streams.len;
    const n = 301;
    const toks = try a.alloc(u32, n);
    const hid = try a.alloc(f32, n * w);
    var prng = std.Random.DefaultPrng.init(93);
    for (toks) |*t| t.* = prng.random().uintLessThan(u32, @intCast(c.vocab_size));
    for (hid) |*v| v.* = prng.random().floatNorm(f32);
    // three chunks: the second starts and ends inside an index group
    for ([_]usize{ 0, 130, 203 }, [_]usize{ 130, 203, n }) |from, to| for (&heads, 0..) |*h, i| {
        mtp_feed.off = i == 0;
        pd.sink_ahead = n + 1 - to; // as a trunk with more of the prompt to come (it is cut short)
        defer pd.sink_ahead = 0;
        try h.feedBatch(hid[from * w .. to * w], toks[from..to]);
        try testing.expectEqual(i == 1, h.dev.?.pf_chunk != null); // kept for the next chunk
        try testing.expectEqual(to, h.state.pos);
        try testing.expectEqual(i == 1, h.dev.?.feed.cap > 0); // the path each was to take
    };
    const close = struct { // |a - b| / |a|
        fn f(x: []const f32, y: []const f32) f64 {
            var d2: f64 = 0;
            var x2: f64 = 0;
            for (x, y) |u, v| {
                d2 += @as(f64, u - v) * (u - v);
                x2 += @as(f64, u) * u;
            }
            return @sqrt(d2 / @max(1e-30, x2));
        }
    }.f;
    try testing.expectEqual(heads[0].tails.items.len, heads[1].tails.items.len);
    try testing.expect(close(heads[0].tails.items, heads[1].tails.items) < 0.03);
    // a draft on it, then again from inside each chunk (rewind reads the tails)
    for ([_]usize{ n, 202, 129, 66 }) |at| {
        for (&heads) |*h| try h.truncate(at);
        const la = try a.dupe(f32, try heads[0].draftLogits(hid[0..w], 5, at));
        const lb = try heads[1].draftLogits(hid[0..w], 5, at);
        std.debug.print("MTP feed, draft at {d}: CPU and GPU logits {d:.4} apart\n", .{ at, close(la, lb) });
        try testing.expect(close(la, lb) < 0.05);
        try testing.expectEqual(0, heads[1].dev.?.feed.cap); // given back before the draft
        try testing.expect(heads[1].dev.?.pf_chunk == null and heads[1].dev.?.pfa == null and heads[1].dev.?.pfs == null);
    }
}
