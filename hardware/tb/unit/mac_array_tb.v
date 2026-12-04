// mac_array_tb.v : unit test for the 8x8 mesh.                       OWNER: Part A
// Print TB_PASS mac_array_tb or TB_FAIL mac_array_tb at the end.
`timescale 1ns/1ps

module mac_array_tb;

parameter bw = 4;
`ifndef PSUM_BW
`define PSUM_BW 24
`endif
parameter psum_bw = `PSUM_BW;
parameter col = 8;
parameter row = 8;

reg clk = 0;
reg reset = 1;
reg [row*bw-1:0] in_w = 0;
reg [psum_bw*col-1:0] in_n = 0;
reg [1:0] inst_w = 0;
reg mode = 0;
reg drain = 0;
reg act_signed = 0;
wire [psum_bw*col-1:0] out_s;
wire [col-1:0] valid;

integer error = 0;
localparam positions = 36;
localparam squeezed_reduction = 72;
localparam wide_reduction = 40 * 9;
localparam fifo_depth = 64;
localparam video_taps = 9;
localparam video_frames = 4;
localparam video_positions = 16;
integer weights [0:row*col-1];
integer activations [0:positions*row-1];
integer ws_observed [0:positions*col-1];
integer frame_codes [0:video_frames*positions*row-1];
integer video_weights [0:video_taps*row*col-1];
integer os_weights [0:wide_reduction*col-1];
integer os_activations [0:wide_reduction*row-1];
integer os_expected [0:row*col-1];
integer seed = 1431;
integer r, c, p;
integer cycles = 0;
integer execute_passes = 0;
integer load_tokens = 0;
integer reset_cycles = 0;
reg previous_execute = 0;

mac_array #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) dut (
        .clk(clk), .reset(reset),
        .in_w(in_w), .in_n(in_n), .inst_w(inst_w),
        .out_s(out_s), .valid(valid),
        .mode(mode), .drain(drain), .act_signed(act_signed));

always #0.5 clk = ~clk;

always @(posedge clk) begin
  cycles <= cycles + 1;
  if (reset) begin
    reset_cycles <= reset_cycles + 1;
    previous_execute <= 0;
  end else begin
    if (inst_w[1] && !previous_execute) execute_passes <= execute_passes + 1;
    if (inst_w[0]) load_tokens <= load_tokens + 1;
    previous_execute <= inst_w[1];
  end
end

task load_weights;
  integer cycle, lane, word_index;
  begin
    for (cycle=0; cycle<row+2*col; cycle=cycle+1) begin
      @(negedge clk);
      inst_w = (cycle < col) ? 2'b01 : 2'b00;
      in_w = 0;
      for (lane=0; lane<row; lane=lane+1) begin
        word_index = cycle-lane-1;
        if (word_index >= 0 && word_index < col)
          in_w[lane*bw +: bw] = weights[lane*col+word_index][bw-1:0];
      end
      @(posedge clk);
      #0.1;
      if (valid !== {col{1'b0}}) begin
        $display("unexpected output valid during weight load");
        error = error + 1;
      end
    end
  end
endtask

task execute_ws;
  integer cycle, lane, position, inner, expected;
  reg expected_valid;
  begin
    for (cycle=0; cycle<positions+row+col; cycle=cycle+1) begin
      @(negedge clk);
      inst_w = (cycle < positions) ? 2'b10 : 2'b00;
      in_w = 0;
      for (lane=0; lane<row; lane=lane+1) begin
        position = cycle-lane-1;
        if (position >= 0 && position < positions)
          in_w[lane*bw +: bw] = activations[position*row+lane][bw-1:0];
      end
      @(posedge clk);
      #0.1;
      for (lane=0; lane<col; lane=lane+1) begin
        position = cycle-row-lane;
        expected_valid = position >= 0 && position < positions;
        if (valid[lane] !== expected_valid) begin
          $display("cycle %0d lane %0d expected valid %b, got %b",
                   cycle, lane, expected_valid, valid[lane]);
          error = error + 1;
        end
        if (expected_valid) begin
          ws_observed[position*col+lane] = $signed(out_s[lane*psum_bw +: psum_bw]);
          expected = 0;
          for (inner=0; inner<row; inner=inner+1)
            expected = expected + activations[position*row+inner] * weights[inner*col+lane];
          if (out_s[lane*psum_bw +: psum_bw] !== expected[psum_bw-1:0]) begin
            $display("position %0d lane %0d expected %0d, got %0d", position,
                     lane, expected, $signed(out_s[lane*psum_bw +: psum_bw]));
            error = error + 1;
          end
        end
      end
    end
  end
endtask

function integer clip_delta;
  input integer difference;
  begin
    if (difference < -8)     clip_delta = -8;
    else if (difference > 7) clip_delta = 7;
    else                     clip_delta = difference;
  end
endfunction

function integer padded_position;
  input integer position;
  input integer tap;
  begin
    // The 4x4 output is gathered from a 6x6 padded input for each 3x3 tap.
    padded_position = (position/4 + tap/3)*6 + position%4 + tap%3;
  end
endfunction

task init_video;
  integer frame, y, x, lane, index;
  begin
    for (frame=0; frame<video_frames; frame=frame+1) begin
      for (y=0; y<6; y=y+1) begin
        for (x=0; x<6; x=x+1) begin
          for (lane=0; lane<row; lane=lane+1) begin
            index = (frame*positions+y*6+x)*row+lane;
            if (x == 0 || x == 5 || y == 0 || y == 5) frame_codes[index] = 0;
            else                                     frame_codes[index] = $random(seed) & 255;
          end
        end
      end
    end
    for (index=0; index<video_taps*row*col; index=index+1)
      video_weights[index] = (index%col == 0) ? -8 : ($random(seed) & 15) - 8;
  end
endtask

task run_video;
  input differential;
  integer sums [0:video_frames*video_positions*col-1];
  integer passes_per_tap, start_cycles, start_passes, start_loads, start_resets;
  integer frame, tap, pass, pos, lane, channel, element, sample, expected, actual;
  reg high_nibble, delta_pass;
  begin
    passes_per_tap = differential ? 5 : 8;
    start_cycles = cycles;
    start_passes = execute_passes;
    start_loads = load_tokens;
    start_resets = reset_cycles;
    for (element=0; element<video_frames*video_positions*col; element=element+1)
      sums[element] = 0;

    for (tap=0; tap<video_taps; tap=tap+1) begin
      @(negedge clk);
      reset = 1;
      @(negedge clk);
      reset = 0;
      for (element=0; element<row*col; element=element+1)
        weights[element] = video_weights[tap*row*col+element];
      load_weights;

      for (pass=0; pass<passes_per_tap; pass=pass+1) begin
        delta_pass = differential && pass >= 2;
        frame = delta_pass ? pass-1 : pass/2;
        high_nibble = !delta_pass && pass%2 == 0;
        act_signed = delta_pass;
        for (element=0; element<positions*row; element=element+1) begin
          sample = frame_codes[frame*positions*row+element];
          if (delta_pass)        activations[element] = clip_delta(sample - frame_codes[element]);
          else if (high_nibble) activations[element] = sample >> 4;
          else                  activations[element] = sample & 15;
        end
        execute_ws;
        for (pos=0; pos<video_positions; pos=pos+1) begin
          for (channel=0; channel<col; channel=channel+1) begin
            element = (frame*video_positions+pos)*col+channel;
            sample = ws_observed[padded_position(pos,tap)*col+channel];
            sums[element] = sums[element] + (high_nibble ? (sample << 4) : sample);
          end
        end
      end
    end
    act_signed = 0;

    // The testbench combines the observed partial sums. Compute the expected
    // output separately as a direct convolution of full-width activation codes.
    for (frame=0; frame<video_frames; frame=frame+1) begin
      for (pos=0; pos<video_positions; pos=pos+1) begin
        for (channel=0; channel<col; channel=channel+1) begin
          actual = sums[(frame*video_positions+pos)*col+channel];
          if (differential && frame != 0) actual = actual + sums[pos*col+channel];
          expected = 0;
          for (tap=0; tap<video_taps; tap=tap+1) begin
            for (lane=0; lane<row; lane=lane+1) begin
              element = padded_position(pos,tap)*row+lane;
              sample = frame_codes[frame*positions*row+element];
              if (differential && frame != 0)
                sample = frame_codes[element] + clip_delta(sample-frame_codes[element]);
              expected = expected + sample * video_weights[(tap*row+lane)*col+channel];
            end
          end
          if (actual !== expected) begin
            $display("video differential=%b frame %0d position %0d lane %0d expected %0d got %0d",
                     differential, frame, pos, channel, expected, actual);
            error = error + 1;
          end
        end
      end
    end
    if (execute_passes-start_passes != video_taps*passes_per_tap ||
        load_tokens-start_loads != video_taps*col || reset_cycles-start_resets != video_taps) begin
      $display("unexpected video execute, weight load or reset count");
      error = error + 1;
    end
    $display("video array differential=%b: %0d passes, %0d tap loads, %0d clocks",
             differential, execute_passes-start_passes, (load_tokens-start_loads)/col,
             cycles-start_cycles);
  end
endtask

task compute_ws_reduction;
  input integer step_count;
  integer first_step, inner, sample, position, channel, lane;
  begin
    for (sample=0; sample<row*col; sample=sample+1)
      os_expected[sample] = 0;
    for (first_step=0; first_step<step_count; first_step=first_step+row) begin
      @(negedge clk);
      reset = 1;
      @(negedge clk);
      reset = 0;
      for (lane=0; lane<row; lane=lane+1) begin
        inner = first_step+lane;
        for (channel=0; channel<col; channel=channel+1)
          weights[lane*col+channel] = (inner < step_count) ? os_weights[inner*col+channel] : 0;
        for (position=0; position<positions; position=position+1)
          activations[position*row+lane] = (position < row && inner < step_count) ?
                                         os_activations[inner*row+position] : 0;
      end
      load_weights;
      execute_ws;
      for (sample=0; sample<row*col; sample=sample+1)
        os_expected[sample] = os_expected[sample] + ws_observed[sample];
    end
  end
endtask

task stream_os;
  input integer first_step;
  input integer count;
  integer cycle, lane, step_index;
  begin
    // Registered issue at E reaches PE(r,c) at E+r+c+1.
    for (cycle=0; cycle<count+row+col-1; cycle=cycle+1) begin
      @(negedge clk);
      inst_w = (cycle < count) ? 2'b10 : 2'b00;
      in_w = 0;
      in_n = 0;
      for (lane=0; lane<row; lane=lane+1) begin
        step_index = cycle-lane-1;
        if (step_index >= 0 && step_index < count)
          in_w[lane*bw +: bw] = os_activations[(first_step+step_index)*row+lane][bw-1:0];
      end
      for (lane=0; lane<col; lane=lane+1) begin
        step_index = cycle-lane-1;
        if (step_index >= 0 && step_index < count)
          in_n[lane*psum_bw +: bw] = os_weights[(first_step+step_index)*col+lane][bw-1:0];
      end
      @(posedge clk);
      #0.1;
      if (valid !== {col{1'b0}}) begin
        $display("unexpected OS output during accumulation");
        error = error + 1;
      end
    end
  end
endtask

task stream_os_chunks;
  input integer step_count;
  integer first_step, chunk_size;
  begin
    for (first_step=0; first_step<step_count; first_step=first_step+fifo_depth) begin
      if (first_step != 0) repeat (19) @(negedge clk);
      chunk_size = step_count - first_step;
      if (chunk_size > fifo_depth) chunk_size = fifo_depth;
      stream_os(first_step, chunk_size);
    end
  end
endtask

task check_drain;
  integer position, lane, expected;
  begin
    @(negedge clk);
    drain = 1;
    in_n = {col*psum_bw{1'b1}};
    for (position=row-1; position>=0; position=position-1) begin
      @(posedge clk);
      // Sample the pre-shift values exactly as the OFIFO does.
      if (valid !== {col{1'b1}}) begin
        $display("missing OS drain valid for row %0d", position);
        error = error + 1;
      end
      for (lane=0; lane<col; lane=lane+1) begin
        expected = os_expected[position*col+lane];
        if (out_s[lane*psum_bw +: psum_bw] !== expected[psum_bw-1:0]) begin
          $display("OS row %0d lane %0d expected %0d, got %0d", position, lane,
                   expected, $signed(out_s[lane*psum_bw +: psum_bw]));
          error = error + 1;
        end
      end
    end
    @(negedge clk);
    drain = 0;
    in_n = 0;
    @(posedge clk);
    #0.1;
    if (valid !== {col{1'b0}}) begin
      $display("OS drain valid persisted past the last row");
      error = error + 1;
    end
  end
endtask

task check_wide_reduction;
  integer step_index, lane;
  begin
    // A synthetic 40-input-channel 3x3 reduction requires more than 16 signed bits.
    for (step_index=0; step_index<wide_reduction; step_index=step_index+1) begin
      for (lane=0; lane<row; lane=lane+1)
        os_activations[step_index*row+lane] = 15;
      for (lane=0; lane<col; lane=lane+1)
        os_weights[step_index*col+lane] = (lane % 2 == 0) ? -8 : 7;
    end
    compute_ws_reduction(wide_reduction);
    if (os_expected[0] !== -43200 || (col > 1 && os_expected[1] !== 37800)) begin
      $display("wide WS reduction produced the wrong totals");
      error = error + 1;
    end
    @(negedge clk);
    mode = 1;
    stream_os_chunks(wide_reduction);
    check_drain;
    $display("wide tiled reduction: K=%0d, psum_bw=%0d", wide_reduction, psum_bw);
  end
endtask

initial begin
  $dumpfile("mac_array_tb.vcd");
  $dumpvars(0, mac_array_tb);
  repeat (4) @(negedge clk);
  reset = 0;

  for (r=0; r<row; r=r+1) begin
    for (c=0; c<col; c=c+1)
      weights[r*col+c] = ($random(seed) & 15) - 8;
    for (p=0; p<positions; p=p+1)
      activations[p*row+r] = $random(seed) & 15;
  end
  load_weights;
  execute_ws;
  init_video;
  run_video(0);
  run_video(1);

  for (p=0; p<squeezed_reduction; p=p+1) begin
    for (r=0; r<row; r=r+1)
      os_activations[p*row+r] = $random(seed) & 15;
    for (c=0; c<col; c=c+1)
      os_weights[p*col+c] = ($random(seed) & 15) - 8;
  end
  compute_ws_reduction(squeezed_reduction);

  // Switch with no reset and preserve sums across the refill pause.
  @(negedge clk);
  mode = 1;
  stream_os_chunks(squeezed_reduction);
  check_drain;

  // A new OS tile after drain must start at zero. Use signed inputs and the
  // same weight codes to also check that the shared MAC interprets both modes.
  act_signed = 1;
  for (r=0; r<row; r=r+1) begin
    os_activations[r] = r % 2 ? 7 : -8;
    for (c=0; c<col; c=c+1)
      os_expected[r*col+c] = os_activations[r] * os_weights[c];
  end
  stream_os(0, 1);
  check_drain;

  @(negedge clk);
  mode = 0;
  act_signed = 0;
  for (r=0; r<row; r=r+1)
    for (c=0; c<col; c=c+1)
      weights[r*col+c] = ($random(seed) & 15) - 8;
  load_weights;
  execute_ws;

  if (psum_bw >= 24) check_wide_reduction;

  if (error == 0) $display("TB_PASS mac_array_tb");
  else            $display("TB_FAIL mac_array_tb (%0d errors)", error);
  $finish;
end

endmodule
