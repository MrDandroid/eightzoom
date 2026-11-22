import type { CSSProperties } from "react";
export function Icon({
  name,
  size = 20,
  style,
}: {
  name: string;
  size?: number;
  style?: CSSProperties;
}) {
  const paths: Record<string, React.ReactNode> = {
    bolt: <path d="M13.5 2 4 13h7l-.5 9L20 10h-7L13.5 2Z" />,
    settings: (
      <>
        <path d="m9 3 .5-1h5l.5 1 .8 2 2 .8 2-.4 2.5 4.3-1.4 1.5-.3 2.2 1.3 1.8-2.5 4.3-2.1-.4-1.8 1.3-.6 2.1h-5l-.6-2.1-1.8-1.3-2.1.4L2.4 15l1.3-1.8-.3-2.2L2 9.5l2.5-4.3 2 .4 2-.8L9 3Z" />
        <circle cx="12" cy="12" r="3.5" />
      </>
    ),
    close: <path d="m6 6 12 12M18 6 6 18" />,
    pause: <path d="M8 5v14M16 5v14" />,
    play: <path d="m8 5 11 7-11 7V5Z" />,
    help: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M9.5 9a2.5 2.5 0 1 1 4 2c-1.5 1-1.5 1.5-1.5 2M12 17h.01" />
      </>
    ),
    history: (
      <>
        <path d="M3 11a9 9 0 1 1 2.6 7M3 4v7h7" />
        <path d="M12 7v5l3 2" />
      </>
    ),
    download: (
      <>
        <path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5" />
      </>
    ),
    arrow: <path d="M4 12h16m-6-6 6 6-6 6" />,
    sound: (
      <>
        <path d="m11 4-6 5H2v6h3l6 5V4Z" />
        <path d="m16 9 6 6m0-6-6 6" />
      </>
    ),
    user: (
      <>
        <circle cx="12" cy="8" r="4" />
        <path d="M4 22v-2a8 8 0 0 1 16 0v2" />
      </>
    ),
    check: <path d="m5 12 4 4L19 6" />,
  };
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      style={style}
      aria-hidden="true"
    >
      {paths[name] ?? paths.help}
    </svg>
  );
}
