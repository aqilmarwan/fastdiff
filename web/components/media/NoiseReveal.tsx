"use client";

/**
 * Media arrives by resolving out of noise (docs/frontend-rebuild-prompt.md,
 * 17.3): the site's one entrance idiom, echoing what the engine does.
 *
 * A WebGL2 canvas over the media draws a field of live static that dissolves
 * away -- coarse noise first, then fine, like a denoise in reverse -- uncovering
 * what is beneath. Only the cover is drawn, so the media itself needs no CORS
 * and stays a plain <img> or <video>. The context exists only while revealing,
 * at most 6 at once (browsers cap live contexts); past that, or without WebGL2,
 * the media resolves from blur with the CSS --animate-resolve instead.
 *
 * Two triggers:
 * - "in-view": for server-rendered media. Anything already on screen when the
 *   page hydrates is simply shown -- covering it would flash -- and anything
 *   below the fold reveals the first time it scrolls in.
 * - "mount": for media created on the client (studio results): covered from
 *   the first frame, revealed once its image has decoded.
 *
 * Under reduced motion or "Pause motion", there is no cover at all.
 */

import { animate } from "motion/react";
import { useEffect, useRef, useState, type ReactNode } from "react";

import { duration, ease } from "@/lib/motion";

import { useMotionPrefs } from "./motion-prefs";

const MAX_ACTIVE = 6;
let active = 0;

const VERTEX = `#version 300 es
in vec2 position;
out vec2 v;
void main() { v = position * 0.5 + 0.5; gl_Position = vec4(position, 0.0, 1.0); }`;

// Cover alpha is 1 where the noise field is above the progress threshold, with
// a soft edge; the cover itself is ink with moving grain, premultiplied.
const FRAGMENT = `#version 300 es
precision highp float;
in vec2 v;
out vec4 color;
uniform float progress;
uniform float time;
uniform vec2 resolution;
float hash(vec2 q) { q = fract(q * vec2(123.34, 456.21)); q += dot(q, q + 45.32); return fract(q.x * q.y); }
float noise(vec2 q) {
  vec2 i = floor(q), f = fract(q);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
void main() {
  vec2 px = v * resolution;
  float field = 0.65 * noise(px / 56.0) + 0.35 * noise(px / 11.0);
  float edge = 0.08;
  float threshold = mix(-edge, 1.0 + edge, progress);
  float cover = smoothstep(threshold - edge, threshold + edge, field);
  float grain = hash(floor(px / 2.0) + fract(time) * 97.0);
  vec3 tone = mix(vec3(0.059), vec3(0.08 + 0.42 * grain), 0.6);
  color = vec4(tone * cover, cover);
}`;

function program(gl: WebGL2RenderingContext): WebGLProgram | null {
  const compile = (type: number, source: string) => {
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    return gl.getShaderParameter(shader, gl.COMPILE_STATUS) ? shader : null;
  };
  const vs = compile(gl.VERTEX_SHADER, VERTEX);
  const fs = compile(gl.FRAGMENT_SHADER, FRAGMENT);
  if (!vs || !fs) return null;
  const linked = gl.createProgram()!;
  gl.attachShader(linked, vs);
  gl.attachShader(linked, fs);
  gl.linkProgram(linked);
  return gl.getProgramParameter(linked, gl.LINK_STATUS) ? linked : null;
}

/** Runs the reveal on `canvas`; resolves when done. Returns false if WebGL2 is unavailable. */
function runReveal(canvas: HTMLCanvasElement, onDone: () => void): (() => void) | false {
  const gl = canvas.getContext("webgl2", { premultipliedAlpha: true, antialias: false });
  const shaders = gl && program(gl);
  if (!gl || !shaders) return false;

  const { width, height } = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(width));
  canvas.height = Math.max(1, Math.round(height));
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.useProgram(shaders);
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const position = gl.getAttribLocation(shaders, "position");
  gl.enableVertexAttribArray(position);
  gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
  const uProgress = gl.getUniformLocation(shaders, "progress");
  const uTime = gl.getUniformLocation(shaders, "time");
  gl.uniform2f(gl.getUniformLocation(shaders, "resolution"), canvas.width, canvas.height);

  const draw = (progress: number) => {
    gl.uniform1f(uProgress, progress);
    gl.uniform1f(uTime, performance.now() / 1000);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };
  draw(0);

  active += 1;
  let released = false;
  const release = () => {
    if (released) return;
    released = true;
    active -= 1;
  };
  const controls = animate(0, 1, {
    duration: duration.cinematic,
    ease: [...ease.cinema],
    onUpdate: draw,
    onComplete: () => {
      release();
      // The canvas is about to unmount for good, so give its context back now
      // rather than waiting for the collector. Only here: a context lost on a
      // canvas that is reused (an effect re-running, as React does in
      // development) stays lost, and every later reveal on it falls back.
      gl.getExtension("WEBGL_lose_context")?.loseContext();
      onDone();
    },
  });
  return () => {
    controls.stop();
    release();
  };
}

type Props = {
  children: ReactNode;
  trigger?: "in-view" | "mount";
  className?: string;
};

type Phase = "shown" | "covered" | "revealing" | "fallback";

export function NoiseReveal({ children, trigger = "in-view", className = "" }: Props) {
  const prefs = useMotionPrefs();
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  // Server render and first paint: shown. The cover goes on only for media
  // that is off screen at hydration, or created on the client.
  const [phase, setPhase] = useState<Phase>(trigger === "mount" && prefs.animate ? "covered" : "shown");

  useEffect(() => {
    const element = box.current;
    if (!element || !prefs.animate) return;
    let stop: (() => void) | false = false;
    let first = true;

    const reveal = async () => {
      const image = element.querySelector("img");
      if (image && !image.complete) await Promise.race([image.decode().catch(() => {}), wait(1500)]);
      if (!canvas.current) return;
      if (active >= MAX_ACTIVE) return setPhase("fallback");
      setPhase("revealing");
      stop = runReveal(canvas.current, () => setPhase("shown"));
      if (stop === false) setPhase("fallback");
    };

    if (trigger === "mount") {
      reveal();
      return () => {
        if (stop) stop();
      };
    }

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (first) {
          first = false;
          // On screen at hydration: leave it alone.
          if (entry.isIntersecting) return observer.disconnect();
          setPhase("covered");
          return;
        }
        if (entry.intersectionRatio >= 0.2) {
          observer.disconnect();
          reveal();
        }
      },
      { threshold: [0, 0.2] },
    );
    observer.observe(element);
    return () => {
      observer.disconnect();
      if (stop) stop();
    };
  }, [prefs.animate, trigger]);

  const covering = prefs.animate && (phase === "covered" || phase === "revealing");
  return (
    <div ref={box} className={`relative ${phase === "fallback" ? "animate-resolve" : ""} ${className}`}>
      {children}
      {covering ? (
        <canvas
          ref={canvas}
          aria-hidden
          className={`pointer-events-none absolute inset-0 size-full ${phase === "covered" ? "bg-ink" : ""}`}
        />
      ) : null}
    </div>
  );
}

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
