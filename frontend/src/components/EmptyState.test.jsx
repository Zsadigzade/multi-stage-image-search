import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import EmptyState from './EmptyState'

describe('EmptyState states the corpus scope before anyone searches', () => {
  it('says what the corpus is about, not just how big it is', () => {
    render(<EmptyState onPickExample={vi.fn()} />)
    const scope = screen.getByTestId('corpus-scope').textContent

    expect(scope).toMatch(/80/)
    expect(scope).toMatch(/everyday/i)
  })

  it('warns that an out-of-domain query still returns results', () => {
    render(<EmptyState onPickExample={vi.fn()} />)
    const scope = screen.getByTestId('corpus-scope').textContent

    expect(scope).toMatch(/nearest/i)
    expect(scope).not.toMatch(/no results|nothing found/i)
  })

  it('offers an out-of-domain example so the behaviour can be seen, not just read', async () => {
    const onPickExample = vi.fn()
    render(<EmptyState onPickExample={onPickExample} />)

    const button = screen.getByRole('button', { name: /welding/i })
    await userEvent.click(button)

    expect(onPickExample).toHaveBeenCalledWith(expect.stringMatching(/welding/i))
  })

  it('uses no shouted label above the examples', () => {
    const { container } = render(<EmptyState onPickExample={vi.fn()} />)

    expect(container.querySelectorAll('.uppercase')).toHaveLength(0)
  })
})
