import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import SearchBar from './SearchBar'

// The search box used to fire a request 400 ms after each keystroke. Typing
// "a dog on a couch" that way costs several searches nobody asked for, shows
// results for prefixes the user was still in the middle of writing, and burns
// through the rate limiter. A search now happens only when it is asked for.
//
// Real timers on purpose: userEvent drives its own delays, and pairing it with
// vi.useFakeTimers() deadlocks the typing helper rather than failing a claim.
const LONGER_THAN_ANY_DEBOUNCE = 700

const settle = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

function renderBar(props = {}) {
  const onTextSearch = vi.fn()
  render(
    <SearchBar
      value=""
      onTextSearch={onTextSearch}
      onImageSearch={() => {}}
      onClear={() => {}}
      imagePreviewUrl={null}
      isLoading={false}
      {...props}
    />
  )
  return { onTextSearch, input: screen.getByRole('textbox') }
}

describe('SearchBar does not search while typing', () => {
  it('stays silent no matter how long the user pauses mid-word', async () => {
    const user = userEvent.setup()
    const { onTextSearch, input } = renderBar()

    await user.type(input, 'a dog')
    await settle(LONGER_THAN_ANY_DEBOUNCE)

    expect(onTextSearch).not.toHaveBeenCalled()
  })
})

describe('SearchBar searches when asked', () => {
  it('searches on Enter with the trimmed query', async () => {
    const user = userEvent.setup()
    const { onTextSearch, input } = renderBar()

    await user.type(input, '  a dog  {Enter}')

    expect(onTextSearch).toHaveBeenCalledTimes(1)
    expect(onTextSearch).toHaveBeenCalledWith('a dog')
  })

  it('searches when the submit button is clicked', async () => {
    // Enter alone leaves anyone driving with a mouse without a way to search.
    const user = userEvent.setup()
    const { onTextSearch, input } = renderBar()

    await user.type(input, 'a dog')
    await user.click(screen.getByRole('button', { name: /^search$/i }))

    expect(onTextSearch).toHaveBeenCalledWith('a dog')
  })

  it('ignores Enter on an empty box', async () => {
    const user = userEvent.setup()
    const { onTextSearch, input } = renderBar()

    await user.type(input, '   {Enter}')

    expect(onTextSearch).not.toHaveBeenCalled()
  })
})
