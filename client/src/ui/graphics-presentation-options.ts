import { RENDER_FPS_CAP_OPTIONS } from "../app/render-fps-cap";

interface DefinitionNode {
  name: string;
  text: string;
  attributes: Array<{ name: string; value: string }>;
  children: DefinitionNode[];
}

function node(name: string, attributes: Record<string, string>,
  children: DefinitionNode[] = []): DefinitionNode {
  return { name, text: "", attributes: Object.entries(attributes)
    .map(([name, value]) => ({ name, value })), children };
}

/** Add the browser presentation options in the unused middle graphics column. */
export function addGraphicsPresentationOptions(definition: DefinitionNode): DefinitionNode {
  if (definition.attributes.some(attribute =>
    attribute.name === "name" && attribute.value === "graphic")) {
    const hasVerticalSync = definition.children.some(child => child.attributes.some(attribute =>
      attribute.name === "name" && attribute.value === "verticalSyncCont"));
    const hasRenderFpsCap = definition.children.some(child => child.attributes.some(attribute =>
      attribute.name === "name" && attribute.value === "renderFpsCapCont"));
    if (hasVerticalSync && hasRenderFpsCap) return definition;
    const additions: DefinitionNode[] = [];
    if (!hasVerticalSync) {
      additions.push(node("Container", { name: "verticalSyncCont", windowSize: "210 20",
        adjust: "295 136" }, [
        node("PlaneCheckButton", { name: "verticalSync", windowSize: "20 20",
          align: "vcenter", enable: "true" }),
        node("Label", { windowRect: "30 0 180 20", align: "vcenter",
          text: "垂直同步（比赛）", textAlign: "left", textRender: "bold16" }),
      ]));
    }
    if (!hasRenderFpsCap) {
      additions.push(node("Container", { name: "renderFpsCapCont", windowSize: "210 56",
        adjust: "295 168" }, [
        node("Label", { windowRect: "0 0 210 20",
          text: "렌더 주사율 (FPS)", textAlign: "left", textRender: "bold16",
          textColor: "255 42 55 80" }),
        node("ComboBox", { name: "renderFpsCap", windowRect: "0 26 180 26",
          frame: "DefaultEdit", listFrame: "DefaultEdit",
          comboListLength: String(RENDER_FPS_CAP_OPTIONS.length * 21) }),
      ]));
    }
    return { ...definition, children: [...definition.children, ...additions] };
  }
  const children = definition.children.map(addGraphicsPresentationOptions);
  // Button styles are keyed by the original resource node's identity.
  return children.some((child, index) => child !== definition.children[index])
    ? { ...definition, children } : definition;
}
