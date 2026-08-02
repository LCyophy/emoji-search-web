import "react";

declare module "react" {
  function useRef<T = undefined>(): React.MutableRefObject<T | undefined>;
}
