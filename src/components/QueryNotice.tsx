import React from 'react';
import { Alert, Banner } from '@grafana/ui';

type Props = React.PropsWithChildren<{
  title: string;
  variant: 'error' | 'warning' | 'success';
}>;

export function QueryNotice({ title, variant, children }: Props) {
  if (Banner) {
    return (
      <Banner title={title} variant={variant}>
        {children}
      </Banner>
    );
  }

  // Grafana supplies @grafana/ui at runtime. Grafana 11 only exports Alert.
  return (
    // eslint-disable-next-line deprecation/deprecation -- compatibility with pre-Banner hosts
    <Alert title={title} severity={variant} bottomSpacing={0}>
      {children}
    </Alert>
  );
}
