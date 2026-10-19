/**
 * Camera-motion presets (docs/video-launch-prompt.md, section 8): a named,
 * tested sentence put at the start of the prompt, in the film language Wan 2.2
 * was trained on. The same templates work on Quick and Cinema, from a prompt or
 * from an image; a preset that fails the optical-flow gate (8.3) on a mode is
 * hidden on that mode, not shipped broken.
 */

export type CameraPreset = {
  id: string;
  name: string;
  /** One plain line under the name. */
  line: string;
  /** The sentence the prompt starts with. */
  template: string;
};

export const CAMERA_PRESETS: CameraPreset[] = [
  { id: "push-in", name: "Push in", line: "Moves closer, slowly", template: "The camera slowly pushes in toward the subject, ending in a medium close-up." },
  { id: "pull-back", name: "Pull back", line: "Reveals the wider scene", template: "The camera slowly pulls back from the subject, revealing the wider scene around it." },
  { id: "orbit", name: "Orbit", line: "Circles the subject", template: "The camera arcs halfway around the subject from left to right at a constant distance, keeping it centred." },
  { id: "crane-up", name: "Crane up", line: "Rises above", template: "The camera rises smoothly on a crane from ground level to a high angle, looking down at the subject." },
  { id: "track", name: "Track", line: "Slides alongside", template: "The camera tracks sideways alongside the subject at a constant distance, with foreground passing between." },
  { id: "handheld", name: "Handheld", line: "Natural, human sway", template: "Handheld camera with a gentle, natural sway, slowly approaching the subject." },
  { id: "fpv", name: "FPV fly-through", line: "Fast drone swoop", template: "A fast FPV drone shot swooping low toward the subject and rising up over it." },
  { id: "locked", name: "Locked off", line: "Camera still, world moves", template: "Static locked-off camera on a tripod; only the scene moves." },
];

export const PRESET_IDS = CAMERA_PRESETS.map((preset) => preset.id) as [string, ...string[]];

export function presetById(id: string | null | undefined): CameraPreset | undefined {
  return id ? CAMERA_PRESETS.find((preset) => preset.id === id) : undefined;
}

/**
 * The prompt the engine is given: the preset's sentence, then the creator's
 * words. This is what ran, and what the job records.
 */
export function composePrompt(prompt: string, presetId: string | null | undefined): string {
  const preset = presetById(presetId);
  const words = prompt.trim();
  return preset ? `${preset.template} ${words}` : words;
}

/** The creator's own words back out of a recorded prompt: composePrompt, undone. */
export function promptWords(prompt: string, presetId: string | null | undefined): string {
  const preset = presetById(presetId);
  return preset && prompt.startsWith(`${preset.template} `) ? prompt.slice(preset.template.length + 1) : prompt;
}
