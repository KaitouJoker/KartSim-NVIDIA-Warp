import assert from "node:assert/strict";
import test from "node:test";
import { addGraphicsPresentationOptions } from "./graphics-presentation-options";

test("graphics presentation controls preserve the resource tree and are not duplicated", () => {
  const original = { name: "Container", text: "", attributes: [], children: [{
    name: "Window", text: "", attributes: [{ name: "name", value: "graphic" }],
    children: [{ name: "Panel", text: "", attributes: [], children: [] }],
  }] };
  const copy = structuredClone(original);
  const result = addGraphicsPresentationOptions(original);
  assert.deepEqual(original, copy);
  assert.equal(result.children[0]!.children.length, 3);
  assert.equal(result.children[0]!.children[0], original.children[0]!.children[0]);
  const vsync = result.children[0]!.children[1]!;
  assert.equal(vsync.children[0]!.name, "PlaneCheckButton");
  assert.ok(vsync.children[0]!.attributes.some(attribute =>
    attribute.name === "name" && attribute.value === "verticalSync"));
  const fpsCap = result.children[0]!.children[2]!;
  assert.equal(fpsCap.children[0]!.name, "Label");
  assert.ok(fpsCap.children[0]!.attributes.some(attribute =>
    attribute.name === "text" && attribute.value === "렌더 주사율 (FPS)"));
  assert.equal(fpsCap.children[1]!.name, "ComboBox");
  assert.ok(fpsCap.children[1]!.attributes.some(attribute =>
    attribute.name === "name" && attribute.value === "renderFpsCap"));
  assert.deepEqual(addGraphicsPresentationOptions(result), result);
});

test("unrelated graphics and sound buttons retain their style lookup identity", () => {
  const button = { name: "TextButton", text: "", attributes: [], children: [] };
  const definition = { name: "Window", text: "", attributes: [], children: [button] };
  assert.equal(addGraphicsPresentationOptions(definition), definition);
  assert.equal(addGraphicsPresentationOptions(definition).children[0], button);
});
