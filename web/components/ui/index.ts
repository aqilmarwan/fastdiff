/**
 * The design system.
 *
 * Everything here is server-safe -- no `"use client"` anywhere under
 * components/ui/ -- which is what lets RSC pages and the client components
 * (KeyManager, Playground) share one set of primitives.
 *
 * Two contexts, one token set: the console uses `Surface` and delineated
 * panels because dense data needs edges; the marketing site separates by
 * whitespace and uses none of them.
 */

export { FOCUS_RING, FOCUS_RING_INSET } from "./focus";
export {
  Button,
  IconButton,
  LinkButton,
  TextLink,
  buttonClass,
  type ButtonSize,
  type ButtonVariant,
} from "./button";
export {
  Field,
  Input,
  Range,
  Select,
  Textarea,
  controlClass,
  type ControlProps,
} from "./field";
export { PageHeader, Panel, Surface, surfaceClass } from "./layout";
export {
  Alert,
  EmptyState,
  ErrorState,
  ListSkeleton,
  PendingState,
  Skeleton,
  Spinner,
  type Tone,
} from "./feedback";
export {
  Badge,
  ListRow,
  Metric,
  PrecisionBadge,
  Row,
  StatTile,
  StatusBadge,
  type BadgeTone,
} from "./data";
export { Price, PriceTag, Receipt, ReceiptChip, type ReceiptLine } from "./money";
