// Value-status hooks of the figure pages (no-ops in the release: every drawn value is a measured result).
export const PRINT = new URLSearchParams(location.search).has("print");
export const stOf = () => "measured";
export const worst = () => "measured";
export const mark = (d, s) => s;
export const tip = () => "";
export const records = () => [];
export const key = () => {};
export const apply = () => {};
