import React from 'react';
import { render, screen } from '@testing-library/react';
import { QueryNotice } from './QueryNotice';

jest.mock('@grafana/ui', () => ({
  Banner: ({ title, variant, children }: React.PropsWithChildren<{ title: string; variant: string }>) => (
    <div aria-label={title} data-variant={variant}>
      {children}
    </div>
  ),
}));

it.each(['warning', 'error', 'success'] as const)('passes %s to the Grafana 13 banner', (variant) => {
  render(
    <QueryNotice title="Query A" variant={variant}>
      Details
    </QueryNotice>
  );
  const banner = screen.getByLabelText('Query A');
  expect(banner).toHaveAttribute('data-variant', variant);
  expect(banner).toHaveTextContent('Details');
});
