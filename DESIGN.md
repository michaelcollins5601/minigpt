---
name: MiniGPT
description: Linen chat in system light and dark themes.
colors:
  bg: "#fffefa"
  side: "#f5f3ed"
  ink: "#2d2926"
  dim: "#716c64"
  edge: "#e5e1d9"
  accent: "#b24d2c"
  pill: "#f2efe9"
  selected: "#e8e4db"
  field: "#fff"
  "on": "#fff"
  danger: "#aa402d"
  bg-dark: "#232220"
  side-dark: "#1c1b19"
  ink-dark: "#f4efe6"
  dim-dark: "#b9b3a9"
  edge-dark: "#3e3b36"
  accent-dark: "#e99a77"
  pill-dark: "#35332f"
  selected-dark: "#37342f"
  field-dark: "#2c2b28"
  on-dark: "#251e18"
  danger-dark: "#ffaf9f"
typography:
  question:
    fontFamily: 'Georgia, "Times New Roman", serif'
    fontSize: "clamp(28px, 4.1vw, 39px)"
    fontWeight: 400
    lineHeight: 1.2
    letterSpacing: "-0.042em"
  reply:
    fontFamily: 'Georgia, "Times New Roman", serif'
    fontSize: "19px"
    lineHeight: 1.52
    letterSpacing: "-0.018em"
  controls:
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif'
    fontSize: "14px"
    lineHeight: 1.5
    letterSpacing: "-0.012em"
  metrics:
    fontFamily: "ui-monospace, monospace"
    fontSize: "12px"
    lineHeight: 1.5
rounded:
  control: "8px"
  bubble: "18px"
  composer: "20px"
  welcome: "23px"
  circle: "50%"
spacing:
  button-gap: "9px"
  reply-gap: "12px"
  turn-gap: "14px"
components:
  new-chat:
    backgroundColor: "{colors.field}"
    rounded: "{rounded.control}"
    padding: "0 12px"
    height: "39px"
  history-current:
    backgroundColor: "{colors.selected}"
    rounded: "{rounded.control}"
    padding: "7px 10px"
  user-message:
    backgroundColor: "{colors.pill}"
    rounded: "{rounded.bubble}"
    padding: "11px 17px"
  assistant-message:
    typography: "{typography.reply}"
    textColor: "{colors.ink}"
  composer:
    backgroundColor: "{colors.field}"
    rounded: "{rounded.composer}"
    padding: "12px 13px 12px 20px"
  composer-welcome:
    rounded: "{rounded.welcome}"
    padding: "14px 13px 14px 20px"
  send:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.on}"
    rounded: "{rounded.circle}"
    size: "36px"
---

# MiniGPT Linen

## Overview

The first screen centers the terracotta lowercase m above the question and message field. Once the conversation begins, the same mark identifies each reply. The composer moves to the foot of the reading column.

## Colors

System follows the operating system by default. Light and Dark override it. The [stylesheet](web/static/style.css) pairs each light value with its dark counterpart using `light-dark()`.

### Primary

Terracotta marks the main action, caret and focus. Use `on` for the symbol inside the action and `danger` for errors and deletion.

### Neutral

Use `bg` for the page, `side` for history and `field` for inputs. Pair `ink` with `dim` for secondary information. Reserve `pill` for prompts and the active developer shortcut, and `selected` for hover and current rows.

## Typography

The question and replies share Georgia. Controls use the platform sans serif. Prompts use 15px text. At widths up to 480px, prompts drop to 14px and replies to 17px, while text inputs grow to 16px. Demo metrics use tabular numerals.

## Layout

Center the 590px reading column in the space beside the collapsible history panel (202–244px). At 690px and below, history becomes a drawer and the column fills the screen with 18px margins. Keep the transcript and history independently scrollable.

## Elevation & Depth

A fine edge separates history from the page. Soft shadows lift New chat and the composer slightly. The options menu casts the widest shadow. A translucent veil covers the page behind the open drawer.

## Shapes

Small rounded rectangles group controls. User messages have softer corners and occupy up to 90% of the column. The circular action stays inside the composer.

## Components

- **History** uses single-line titles with ellipses. The current row gains weight and a tinted background.
- **Messages** align prompts to the right. Replies begin with the 23px [mark](web/static/mark.svg) and flow directly on the page.
- **Composer** gains an accent border on focus. The arrow gains color when the prompt contains text and brightens on hover and becomes a stop square while the reply streams.
- **Buttons** show a 2px keyboard focus ring and dim to 45% opacity when disabled. Coarse pointers get a minimum 44px target.

## Interaction

Preserve the writing area when vertical space is limited. Keep metrics inside Developer mode. Ask for confirmation before deleting a chat, with keyboard focus on Cancel.
